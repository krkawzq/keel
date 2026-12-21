# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.keel.models.deepseek_v41 import ops

VOCAB_FULL = 129280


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
        scaled = torch.where(
            scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled
        )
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
