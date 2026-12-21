# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

from vllm.keel.models.deepseek_v41 import ops


def _make_clustered_mxfp4_index_data(
    *,
    num_tokens_q: int,
    num_kv_rows: int,
    rows_per_page: int,
    device: torch.device,
    seed: int = 1234,
    needle_positions: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate realistic topic-clustered + RoPE MXFP4 Q/K tensors with optional needles."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    num_pages = (num_kv_rows + rows_per_page - 1) // rows_per_page
    inv_sqrt_d = 128.0**-0.5
    # Reserve topic 0 as an orthogonal needle direction so post-RMSNorm needles have
    # strictly higher cosine similarity with Q than all background pages.
    n_topics = 33
    topic_vecs = torch.randn(
        (n_topics, 128), generator=g, device=device, dtype=torch.float32
    )
    topic_vecs = topic_vecs / topic_vecs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    page_topics = 1 + ((torch.arange(num_pages, device=device) // 8) % (n_topics - 1))

    # Per-page paragraph topic + realistic 30% L2 intra-page variation + YaRN RoPE.
    k_fp32 = (
        topic_vecs[page_topics]
        .unsqueeze(1)
        .expand(num_pages, rows_per_page, 128)
        .clone()
    )
    k_fp32 += (0.30 * inv_sqrt_d) * torch.randn(
        (num_pages, rows_per_page, 128), generator=g, device=device, dtype=torch.float32
    )
    pos = torch.arange(
        num_pages * rows_per_page, device=device, dtype=torch.float32
    ).view(num_pages, rows_per_page, 1)
    freqs = (
        10000.0 ** (-torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0)
    ) / 32.0
    ang = pos * freqs.view(1, 1, 32)
    cos_a, sin_a = torch.cos(ang), torch.sin(ang)
    k_r0 = k_fp32[..., 64::2]
    k_r1 = k_fp32[..., 65::2]
    k_fp32[..., 64::2] = k_r0 * cos_a - k_r1 * sin_a
    k_fp32[..., 65::2] = k_r0 * sin_a + k_r1 * cos_a

    # Build Q aligned with topic 1 (background target) + strong alignment with needle topic 0.
    q_dir = 0.55 * topic_vecs[1] + 0.835 * topic_vecs[0]
    q_dir = q_dir / q_dir.norm().clamp_min(1e-6)
    if needle_positions:
        for np_pos in needle_positions:
            p = np_pos // rows_per_page
            r = np_pos % rows_per_page
            if p < num_pages:
                k_fp32[p, r] = q_dir.clone()

    # Quantize K directly into planar MXFP4 [num_pages, rows_per_page, 68] uint8 using native store.
    k_flat = k_fp32.reshape(-1, 128).to(torch.bfloat16).contiguous()
    n_k = k_flat.shape[0]
    k_cache = torch.zeros(
        (num_pages, rows_per_page, 68), dtype=torch.uint8, device=device
    )
    cos_sin_id = torch.zeros(
        (max(n_k, num_tokens_q, 64), 64), dtype=torch.float32, device=device
    )
    cos_sin_id[:, :32] = 1.0  # identity RoPE since k_fp32 already rotated
    rms_w = torch.ones((128,), dtype=torch.float32, device=device)
    pos_i32 = torch.arange(n_k, dtype=torch.int32, device=device)
    slots_i64 = torch.arange(n_k, dtype=torch.int64, device=device)
    ops.indexer_k_norm_rope_mxfp4_store(
        k_flat, pos_i32, cos_sin_id, rms_w, 1e-6, k_cache, slots_i64, compress_ratio=1
    )

    q_bf16 = (
        (
            q_dir.view(1, 1, 128).expand(num_tokens_q, 32, 128)
            + (0.35 * inv_sqrt_d)
            * torch.randn((num_tokens_q, 32, 128), generator=g, device=device)
        )
        .to(torch.bfloat16)
        .contiguous()
    )
    w_in = (0.5 + 0.5 * torch.rand((num_tokens_q, 32), generator=g, device=device)).to(
        torch.float32
    )
    q_pos = torch.zeros((num_tokens_q,), dtype=torch.int32, device=device)
    q_quant, q_scale, weights = ops.indexer_q_rope_mxfp4_quant(
        q_pos,
        q_bf16,
        cos_sin_id,
        w_in,
        softmax_scale=128.0**-0.5,
        head_scale=32.0**-0.5,
    )
    page_table = torch.arange(num_pages, dtype=torch.int32, device=device).unsqueeze(0)
    return q_quant, q_scale, weights, k_cache, page_table
