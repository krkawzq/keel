# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

from tests.keel.helpers.mla import (
    _build_mla_case,
)
from vllm.keel.models.deepseek_v41 import ops


def _build_realkv_div_case(
    *,
    long_kv: int,
    B: int,
    R: int,
    ctx: int,
    tp_size: int,
    device: torch.device,
    overlap: float = 0.65,
    seed: int = 12000,
    topk_width: int = 512,
    fixed_counts: list[int] | None = None,
):
    """Build a realistic scattered-page realKV_div Verify/Decode case with controlled overlap."""
    mode = ops.MLA_MODE_DECODE if R == 1 else ops.MLA_MODE_VERIFY
    kwargs, out, ref_meta = _build_mla_case(
        mode, long_kv, B, R, ctx, tp_size, device, seed=seed
    )

    if long_kv != ops.LONG_KV_NONE:
        g = torch.Generator(device=device).manual_seed(seed + 777)
        compress_ratio = 2 if long_kv == ops.LONG_KV_C2 else 1
        rpp = ref_meta["long"]["rows_per_page"]
        n_pages = ref_meta["long"]["page_table"].shape[1]
        max_slot = max(1, min(ctx // compress_ratio, n_pages * rpp))

        T = B * R
        base_cnt = min(topk_width, max_slot)
        pos = torch.empty((B, R, 512), dtype=torch.int32, device=device)
        cnt = torch.zeros((B, R), dtype=torch.int32, device=device)

        # Unique sorted base positions per request.
        for b in range(B):
            k0 = fixed_counts[0] if fixed_counts is not None else base_cnt
            k0 = min(k0, max_slot)
            if k0 > 0:
                perm = torch.randperm(max_slot, device=device, generator=g)[:k0]
                b0, _ = torch.sort(perm.to(torch.int32))
                pos[b, 0, :k0] = b0
                pos[b, 0, k0:] = 0
                cnt[b, 0] = k0
                n_diff = int(round(k0 * (1.0 - overlap)))
                for r in range(1, R):
                    kr = fixed_counts[r] if fixed_counts is not None else k0
                    kr = min(kr, max_slot)
                    if kr > 0:
                        cand = b0[:kr].clone()
                        if n_diff > 0 and kr > 0 and max_slot > kr:
                            n_rep = min(n_diff, kr)
                            extra = torch.randperm(
                                max_slot, device=device, generator=g
                            )[: kr + n_rep].to(torch.int32)
                            # Keep first (kr - n_rep) from b0 and replace tail with unique positions.
                            keep = cand[: kr - n_rep]
                            # Deduplicate via torch.unique to guarantee strictly unique sorted top-k.
                            merged = torch.unique(torch.cat([keep, extra]), sorted=True)
                            if merged.numel() >= kr:
                                cand = merged[:kr]
                            else:
                                cand = merged
                        cand, _ = torch.sort(cand)
                        actual_k = int(cand.numel())
                        pos[b, r, :actual_k] = cand
                        pos[b, r, actual_k:] = 0
                        cnt[b, r] = actual_k

        topk_pos = pos.reshape(T, 512).contiguous()
        topk_cnt = cnt.reshape(T).contiguous()
        kwargs["topk_positions"] = topk_pos
        kwargs["topk_counts"] = topk_cnt
        ref_meta["topk_pos"] = topk_pos
        ref_meta["topk_cnt"] = topk_cnt

    return kwargs, out, ref_meta
