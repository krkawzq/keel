# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import torch.distributed as dist

H = 5120
STREAMS = 4


def _make_comm(kops, rank: int, world: int, max_rows: int) -> int:
    kops.mhc_prepare()
    handle = int(kops.mhc_comm_create(rank, world, max_rows, True, True))
    for kind in (0, 1):
        while True:
            blob = kops.mhc_comm_export_blob(handle, kind)
            blobs = [None] * world
            dist.all_gather_object(blobs, blob.numpy().tobytes())
            packed = torch.frombuffer(bytearray(b"".join(blobs)), dtype=torch.uint8)
            if int(kops.mhc_comm_import_blobs(handle, kind, packed)) == 0:
                break
    dist.barrier()
    return handle


def _ref_post_pre_fp32(
    x_sum_bf16: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    res_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
    engram_kv: torch.Tensor | None = None,
    engram_weight: torch.Tensor | None = None,
    engram_q_weight: torch.Tensor | None = None,
    engram_k_weight: torch.Tensor | None = None,
    engram_token_mask: torch.Tensor | None = None,
    engram_clamp: float = 1e-6,
    rms_norm_eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure PyTorch FP32 reference for mHC post + optional engram + pre + RMSNorm."""
    x = x_sum_bf16.float()
    r = residual.float()
    pm = post_mix.float()
    rm = res_mix.float()
    pr = pre_mix.float()

    # res_out[t, k, h] = sum_j rm[t, j, k] * r[t, j, h] + pm[t, k] * x[t, h]
    mixed = torch.einsum("tjk,tjh->tkh", rm, r) + pm.unsqueeze(-1) * x.unsqueeze(1)
    mixed_bf16 = mixed.to(torch.bfloat16)
    aux_ref = mixed_bf16.float().mean(dim=1).to(torch.bfloat16)

    next_res = mixed_bf16.float()
    if engram_kv is not None:
        kv = engram_kv.view(-1, STREAMS + 1, H).float()
        keys = kv[:, :STREAMS, :]
        val = kv[:, STREAMS, :]
        if engram_weight is not None:
            qk = engram_weight.float().unsqueeze(0)
        else:
            assert engram_q_weight is not None and engram_k_weight is not None
            qk = engram_q_weight.float().unsqueeze(
                0
            ) * engram_k_weight.float().unsqueeze(0)
        hh = (next_res * next_res).sum(dim=-1)
        kk = (keys * keys).sum(dim=-1)
        dot = (next_res * qk * keys).sum(dim=-1)
        inv_h = torch.rsqrt(hh / float(H) + rms_norm_eps)
        inv_k = torch.rsqrt(kk / float(H) + rms_norm_eps)
        score = dot * (inv_h * inv_k) * (float(H) ** -0.5)
        mag = torch.sqrt(torch.clamp(score.abs(), min=engram_clamp))
        gate_in = torch.where(score < 0.0, -mag, mag)
        gate = torch.sigmoid(gate_in)
        if engram_token_mask is not None:
            gate = torch.where(
                engram_token_mask.bool().unsqueeze(-1), gate, torch.zeros_like(gate)
            )
        next_res = (
            (next_res + gate.unsqueeze(-1) * val.unsqueeze(1))
            .to(torch.bfloat16)
            .float()
        )

    res_out = next_res.to(torch.bfloat16)
    x_col = torch.einsum("tk,tkh->th", pr, res_out.float()).to(torch.bfloat16).float()
    rstd = torch.rsqrt((x_col * x_col).mean(dim=-1, keepdim=True) + norm_eps)
    normed = (x_col * rstd * norm_weight.float()).to(torch.bfloat16)
    return res_out, normed, aux_ref
