# SPDX-License-Identifier: Apache-2.0
"""SM90a native tests for Lightning Indexer C1 candidate-only rescore."""

from __future__ import annotations

import pytest
import torch

from tests.keel.helpers.native import has_native_ops

INDEX_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_TOPK = 512
CANDIDATE_BLOCK_SIZE = 8
INDEX_K_ROW_BYTES = 68

_E2M1_LUT = (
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
)


_HAS_INDEXER_NATIVE = has_native_ops("indexer_c1_rescore")

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not _HAS_INDEXER_NATIVE,
        reason="Requires SM90 (Hopper) CUDA device with compiled keel_deepseek_v41 indexer _C.so",
    ),
]


def _make_cos_sin(max_pos: int, device: torch.device) -> torch.Tensor:
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0)
    )
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()


def _dequant_mxfp4(packed_u8: torch.Tensor, scales_u8: torch.Tensor) -> torch.Tensor:
    """Dequantize packed MXFP4 [..., 64] uint8 + [..., 4] uint8 UE8M0 to [..., 128] float32."""
    orig = packed_u8.shape[:-1]
    dev = packed_u8.device
    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=dev)
    b = packed_u8.to(torch.int32)
    lo = lut[b & 0xF]
    hi = lut[(b >> 4) & 0xF]
    vals = torch.stack((lo, hi), dim=-1).reshape(*orig, 4, 32)
    # Match IEEE UE8M0 decode (0 -> 0.0f, e in 1..254 -> 2^(e - 127)).
    scale_bits = scales_u8.to(torch.int32) << 23
    scales = scale_bits.view(torch.float32)
    return (vals * scales.unsqueeze(-1)).reshape(*orig, 128)


def _dequant_paged_k_all(
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: list[int],
    tokens_per_page: int,
) -> list[torch.Tensor]:
    """Dequantize each request's logical K rows [L, 128] float32 from planar 68B pages."""
    device = index_k_cache.device
    k_flat = index_k_cache.view(index_k_cache.shape[0], -1)
    # Handle strided LayerMajor pools via slice up to page_bytes.
    page_bytes = tokens_per_page * INDEX_K_ROW_BYTES
    data_bytes = tokens_per_page * 64
    pt_cpu = page_table.cpu().tolist()
    result: list[torch.Tensor] = []
    for r, length in enumerate(seq_lens):
        if length <= 0:
            result.append(torch.empty((0, 128), dtype=torch.float32, device=device))
            continue
        n_pages = (length + tokens_per_page - 1) // tokens_per_page
        phys_ids = torch.tensor(pt_cpu[r][:n_pages], dtype=torch.long, device=device)
        pages = k_flat.index_select(0, phys_ids)[:, :page_bytes]
        data = pages[:, :data_bytes].reshape(n_pages * tokens_per_page, 64)[:length]
        scales = pages[:, data_bytes:page_bytes].reshape(n_pages * tokens_per_page, 4)[:length]
        result.append(_dequant_mxfp4(data, scales))
    return result


def _reference_c1_rescore(
    *,
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    index_k_cache: torch.Tensor,
    page_table: torch.Tensor,
    row_requests: torch.Tensor,
    row_causal_limits: torch.Tensor,
    candidate_blocks: torch.Tensor,
    tokens_per_page: int,
) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    """Exact FP32 reference returning (topk_indices [T, 512], per-row valid pos, per-row scores)."""
    device = q_quant.device
    T = q_quant.shape[0]
    num_reqs = page_table.shape[0]
    req_cpu = row_requests.cpu().tolist()
    lim_cpu = row_causal_limits.cpu().tolist()

    max_len_per_req = [0] * num_reqs
    for r, lim in zip(req_cpu, lim_cpu):
        if 0 <= r < num_reqs and lim > max_len_per_req[r]:
            max_len_per_req[r] = lim

    k_by_req = _dequant_paged_k_all(index_k_cache, page_table, max_len_per_req, tokens_per_page)

    if q_scale.dim() == 2:
        q_scale_u8 = q_scale.view(torch.uint8).reshape(T, INDEX_HEADS, 4)
    else:
        q_scale_u8 = q_scale
    q_f32 = _dequant_mxfp4(q_quant.view(torch.uint8), q_scale_u8)  # [T, 32, 128]

    out = torch.full((T, INDEX_TOPK), -1, dtype=torch.int32, device=device)
    valid_pos_list: list[torch.Tensor] = []
    valid_score_list: list[torch.Tensor] = []

    for t in range(T):
        r = req_cpu[t]
        lim = lim_cpu[t]
        if lim <= 0 or r < 0 or r >= num_reqs:
            valid_pos_list.append(torch.empty((0,), dtype=torch.int64, device=device))
            valid_score_list.append(torch.empty((0,), dtype=torch.float32, device=device))
            continue

        cands = candidate_blocks[t]
        max_blk = (lim + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
        valid_blks = cands[(cands >= 0) & (cands < max_blk)].to(torch.long)
        if valid_blks.numel() == 0:
            valid_pos_list.append(torch.empty((0,), dtype=torch.int64, device=device))
            valid_score_list.append(torch.empty((0,), dtype=torch.float32, device=device))
            continue

        offs = torch.arange(CANDIDATE_BLOCK_SIZE, dtype=torch.long, device=device)
        positions = (valid_blks.unsqueeze(1) * CANDIDATE_BLOCK_SIZE + offs.unsqueeze(0)).reshape(-1)
        positions = positions[positions < lim]
        if positions.numel() == 0:
            valid_pos_list.append(torch.empty((0,), dtype=torch.int64, device=device))
            valid_score_list.append(torch.empty((0,), dtype=torch.float32, device=device))
            continue

        k_rows = k_by_req[r].index_select(0, positions)  # [M, 128]
        dots = torch.matmul(k_rows, q_f32[t].transpose(0, 1))  # [M, 32]
        scores = torch.matmul(torch.relu(dots), weights[t])  # [M]
        valid_pos_list.append(positions)
        valid_score_list.append(scores)

        n = positions.numel()
        if n <= INDEX_TOPK:
            sel = torch.sort(positions).values.to(torch.int32)
            out[t, :n] = sel
        else:
            # Deterministic total order: score descending, position ascending.
            order_pos = torch.argsort(positions, stable=True)
            pos_sorted = positions[order_pos]
            sc_sorted = scores[order_pos]
            # Negated scores with stable sort puts higher scores first and smaller pos first on ties.
            top_idx = torch.argsort(-sc_sorted, stable=True)[:INDEX_TOPK]
            sel = torch.sort(pos_sorted[top_idx]).values.to(torch.int32)
            out[t, :INDEX_TOPK] = sel

    return out, valid_pos_list, valid_score_list


def _populate_paged_index_k(
    *,
    seq_lens: list[int],
    tokens_per_page: int,
    cos_sin: torch.Tensor,
    device: torch.device,
    extra_page_stride_bytes: int = 0,
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Populate a realistic non-contiguous paged MXFP4 index_k_cache via vLLM's real store kernel."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    num_reqs = len(seq_lens)
    pages_per_req = [(L + tokens_per_page - 1) // tokens_per_page for L in seq_lens]
    max_pages = max(pages_per_req, default=1)
    total_pages = sum(pages_per_req) + 4  # spare unused pages

    page_bytes = tokens_per_page * INDEX_K_ROW_BYTES
    stride_bytes = page_bytes + extra_page_stride_bytes
    assert stride_bytes % 16 == 0
    raw_pool = torch.zeros((total_pages, stride_bytes), dtype=torch.uint8, device=device)
    index_k_cache = torch.as_strided(
        raw_pool,
        size=(total_pages, tokens_per_page, INDEX_K_ROW_BYTES),
        stride=(stride_bytes, INDEX_K_ROW_BYTES, 1),
    )

    # Permute physical page IDs so logical pages are scattered across physical memory.
    perm = torch.randperm(total_pages, generator=gen, device=device, dtype=torch.int32)
    page_table = torch.full((num_reqs, max_pages), -1, dtype=torch.int32, device=device)
    slot_list: list[torch.Tensor] = []
    pos_list: list[torch.Tensor] = []
    cursor = 0
    for r, (L, npg) in enumerate(zip(seq_lens, pages_per_req)):
        if npg == 0:
            continue
        req_phys = perm[cursor : cursor + npg]
        cursor += npg
        page_table[r, :npg] = req_phys
        logical = torch.arange(L, dtype=torch.int64, device=device)
        p_idx = logical // tokens_per_page
        in_p = logical % tokens_per_page
        slots = req_phys[p_idx].to(torch.int64) * tokens_per_page + in_p
        slot_list.append(slots)
        pos_list.append(logical)

    if slot_list:
        all_slots = torch.cat(slot_list, dim=0)
        all_pos = torch.cat(pos_list, dim=0)
        total_toks = all_slots.numel()
        k_pre = torch.randn((total_toks, INDEX_HEAD_DIM), generator=gen, device=device, dtype=torch.bfloat16)
        rms_w = torch.ones((INDEX_HEAD_DIM,), device=device, dtype=torch.bfloat16)
        torch.ops.keel_deepseek_v41.indexer_k_norm_rope_mxfp4_store(
            k_pre,
            all_pos,
            cos_sin,
            rms_w,
            1e-6,
            index_k_cache,
            all_slots,
            1,
        )

    return index_k_cache, page_table


def _make_q_and_weights(
    positions: torch.Tensor,
    cos_sin: torch.Tensor,
    device: torch.device,
    seed: int = 5678,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate SM90a MXFP4 Q and FP32 weights matching vLLM's fused_indexer_q_rope_quant."""
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    T = positions.shape[0]
    q_bf16 = torch.randn((T, INDEX_HEADS, INDEX_HEAD_DIM), generator=gen, device=device, dtype=torch.bfloat16)
    w_bf16 = torch.randn((T, INDEX_HEADS), generator=gen, device=device, dtype=torch.bfloat16)
    q_packed, q_scale, weights = torch.ops.keel_deepseek_v41.indexer_q_rope_mxfp4_quant(
        positions.to(torch.int64),
        q_bf16,
        cos_sin,
        w_bf16,
        INDEX_HEAD_DIM**-0.5,
        INDEX_HEADS**-0.5,
    )
    return q_packed, q_scale, weights


def _make_candidate_blocks(
    limits: list[int],
    max_cand_blocks: int,
    device: torch.device,
    *,
    unsorted: bool = True,
    inject_invalid_ratio: float = 0.0,
    inject_oob_blocks: bool = False,
    seed: int = 999,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    T = len(limits)
    out = torch.full((T, max_cand_blocks), -1, dtype=torch.int32)
    for t, lim in enumerate(limits):
        if lim <= 0:
            continue
        n_blks = (lim + CANDIDATE_BLOCK_SIZE - 1) // CANDIDATE_BLOCK_SIZE
        k = min(n_blks, max_cand_blocks)
        if inject_invalid_ratio > 0.0:
            k = max(0, int(k * (1.0 - inject_invalid_ratio)))
        if k > 0:
            chosen = torch.randperm(n_blks, generator=gen, dtype=torch.int32)[:k]
            if not unsorted:
                chosen = torch.sort(chosen).values
            # Place chosen blocks at random columns when unsorted so -1 sentinels are interspersed.
            if unsorted and k < max_cand_blocks:
                cols = torch.randperm(max_cand_blocks, generator=gen)[:k]
                out[t, cols] = chosen
            else:
                out[t, :k] = chosen
        if inject_oob_blocks and k < max_cand_blocks:
            # Sprinkle out-of-causal-limit blocks into empty slots to verify causal clamping.
            empty_cols = (out[t] < 0).nonzero(as_tuple=False).reshape(-1)
            n_oob = min(8, empty_cols.numel())
            for j in range(n_oob):
                out[t, empty_cols[j]] = n_blks + j
    return out.to(device)


def _assert_rescore_matches_reference(
    actual: torch.Tensor,
    ref_topk: torch.Tensor,
    valid_pos_list: list[torch.Tensor],
    valid_score_list: list[torch.Tensor],
    row_causal_limits: torch.Tensor,
    *,
    min_recall: float = 0.996,
    max_boundary_score_gap: float = 1e-2,
) -> float:
    """Verify strict invariants (bounds, uniqueness, sorting, padding) and top-512 accuracy."""
    T = actual.shape[0]
    lim_cpu = row_causal_limits.cpu().tolist()
    total_recall = 0.0
    scored_rows = 0

    for t in range(T):
        act_row = actual[t].cpu().tolist()
        ref_row = ref_topk[t].cpu().tolist()
        lim = lim_cpu[t]

        act_valid = [x for x in act_row if x >= 0]
        ref_valid = [x for x in ref_row if x >= 0]

        # 1. Valid count must match min(eligible, 512) and trailing slots must be -1.
        assert len(act_valid) == len(ref_valid), (
            f"row {t}: valid count mismatch actual={len(act_valid)} vs ref={len(ref_valid)}"
        )
        assert act_row[: len(act_valid)] == act_valid, f"row {t}: non-contiguous -1 padding"
        assert all(x == -1 for x in act_row[len(act_valid) :]), f"row {t}: non--1 tail"

        # 2. Strictly sorted ascending, unique, and strictly within [0, causal_limit).
        assert act_valid == sorted(act_valid), f"row {t}: output not sorted ascending"
        assert len(set(act_valid)) == len(act_valid), f"row {t}: duplicate indices"
        assert all(0 <= x < lim for x in act_valid), (
            f"row {t}: causal limit violation (lim={lim}, max={max(act_valid, default=-1)})"
        )

        # 3. Every selected index must belong to the candidate set.
        vpos = valid_pos_list[t].cpu().tolist()
        vsc = valid_score_list[t].cpu().tolist()
        pos_to_score = dict(zip(vpos, vsc))
        for x in act_valid:
            assert x in pos_to_score, f"row {t}: selected non-candidate token {x}"

        # 4. Short-context / <= 512 eligible tokens must be 100% exact set match.
        if len(vpos) <= INDEX_TOPK:
            assert act_valid == ref_valid, f"row {t}: exact set mismatch for eligible={len(vpos)}"
            continue

        scored_rows += 1
        act_set = set(act_valid)
        ref_set = set(ref_valid)
        overlap = len(act_set & ref_set)
        recall = overlap / INDEX_TOPK
        total_recall += recall
        assert recall >= min_recall, f"row {t}: recall={recall:.4f} < {min_recall}"

        # 5. Any boundary swap from FP8 WGMMA vs FP32 accumulation must sit near the 512th score.
        if act_set != ref_set:
            ref_scores_sorted = sorted((pos_to_score[x] for x in ref_valid), reverse=True)
            kth_score = ref_scores_sorted[-1]
            scale_norm = max(1.0, abs(ref_scores_sorted[0] - kth_score))
            for x in act_set - ref_set:
                gap = (kth_score - pos_to_score[x]) / scale_norm
                assert gap <= max_boundary_score_gap, (
                    f"row {t}: swapped token {x} has normalized score gap {gap:.5f} "
                    f"(score={pos_to_score[x]:.5f}, kth={kth_score:.5f})"
                )

    return total_recall / scored_rows if scored_rows > 0 else 1.0


@pytest.mark.parametrize("tokens_per_page", [64, 128])
@pytest.mark.parametrize("batch_size", [1, 32])
def test_decode_split_k_accuracy(tokens_per_page: int, batch_size: int) -> None:
    device = torch.device("cuda")
    seq_lens = [3200 + 137 * i for i in range(batch_size)]
    max_pos = max(seq_lens) + 16
    cos_sin = _make_cos_sin(max_pos, device)

    index_k_cache, page_table = _populate_paged_index_k(
        seq_lens=seq_lens,
        tokens_per_page=tokens_per_page,
        cos_sin=cos_sin,
        device=device,
        seed=100 + batch_size + tokens_per_page,
    )
    q_positions = torch.tensor([L - 1 for L in seq_lens], dtype=torch.int64, device=device)
    q_packed, q_scale, weights = _make_q_and_weights(q_positions, cos_sin, device, seed=200 + batch_size)
    row_requests = torch.arange(batch_size, dtype=torch.int32, device=device)
    row_causal_limits = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    cand_blocks = _make_candidate_blocks(
        seq_lens,
        max_cand_blocks=2048,
        device=device,
        unsorted=True,
        inject_invalid_ratio=0.1,
        inject_oob_blocks=True,
        seed=300 + batch_size,
    )

    ws_bytes = torch.ops.keel_deepseek_v41.indexer_c1_rescore_workspace_bytes(batch_size, 2048)
    workspace = torch.empty((max(1, ws_bytes),), dtype=torch.uint8, device=device)
    out = torch.full((batch_size, INDEX_TOPK), -99, dtype=torch.int32, device=device)

    torch.ops.keel_deepseek_v41.indexer_c1_rescore(
        q_packed,
        q_scale,
        weights,
        index_k_cache,
        page_table,
        row_requests,
        row_causal_limits,
        cand_blocks,
        out,
        tokens_per_page,
        CANDIDATE_BLOCK_SIZE,
        workspace if ws_bytes > 0 else None,
    )

    ref_topk, vpos, vsc = _reference_c1_rescore(
        q_quant=q_packed,
        q_scale=q_scale,
        weights=weights,
        index_k_cache=index_k_cache,
        page_table=page_table,
        row_requests=row_requests,
        row_causal_limits=row_causal_limits,
        candidate_blocks=cand_blocks,
        tokens_per_page=tokens_per_page,
    )
    recall = _assert_rescore_matches_reference(out, ref_topk, vpos, vsc, row_causal_limits)
    assert recall >= 0.996


def test_verify_ragged_causal_and_mtp_noncausal() -> None:
    """Verify ragged causal limits (draft tokens strictly causal) and MTP non-causal block limits."""
    device = torch.device("cuda")
    tokens_per_page = 64
    base_lens = [1500, 2049, 600, 4097]
    draft_k = 5
    seq_lens = [L + draft_k for L in base_lens]
    cos_sin = _make_cos_sin(max(seq_lens) + 16, device)
    index_k_cache, page_table = _populate_paged_index_k(
        seq_lens=seq_lens,
        tokens_per_page=tokens_per_page,
        cos_sin=cos_sin,
        device=device,
        extra_page_stride_bytes=256,  # strided LayerMajor pool test
        seed=401,
    )

    T = len(base_lens) * draft_k
    q_pos_list: list[int] = []
    req_list: list[int] = []
    verify_limits: list[int] = []
    mtp_limits: list[int] = []
    for r, base in enumerate(base_lens):
        for j in range(draft_k):
            q_pos_list.append(base + j)
            req_list.append(r)
            verify_limits.append(base + j + 1)
            mtp_limits.append(base + draft_k)

    q_positions = torch.tensor(q_pos_list, dtype=torch.int64, device=device)
    q_packed, q_scale, weights = _make_q_and_weights(q_positions, cos_sin, device, seed=402)
    row_requests = torch.tensor(req_list, dtype=torch.int32, device=device)

    # Give every row candidate blocks covering up to base + draft_k so Verify must strictly
    # mask out tokens >= base + j + 1 even inside the shared boundary block!
    cand_blocks = _make_candidate_blocks(
        mtp_limits,
        max_cand_blocks=512,
        device=device,
        unsorted=True,
        inject_oob_blocks=True,
        seed=403,
    )

    for mode_name, limits_list in (("verify", verify_limits), ("mtp", mtp_limits)):
        limits = torch.tensor(limits_list, dtype=torch.int32, device=device)
        out = torch.full((T, INDEX_TOPK), -99, dtype=torch.int32, device=device)
        # Also exercise 3D uint8 q_scale [T, 32, 4] on MTP path.
        q_scale_arg = q_scale.view(torch.uint8).reshape(T, INDEX_HEADS, 4) if mode_name == "mtp" else q_scale
        torch.ops.keel_deepseek_v41.indexer_c1_rescore(
            q_packed,
            q_scale_arg,
            weights,
            index_k_cache,
            page_table,
            row_requests,
            limits,
            cand_blocks,
            out,
            tokens_per_page,
            CANDIDATE_BLOCK_SIZE,
            None,
        )
        ref_topk, vpos, vsc = _reference_c1_rescore(
            q_quant=q_packed,
            q_scale=q_scale_arg,
            weights=weights,
            index_k_cache=index_k_cache,
            page_table=page_table,
            row_requests=row_requests,
            row_causal_limits=limits,
            candidate_blocks=cand_blocks,
            tokens_per_page=tokens_per_page,
        )
        _assert_rescore_matches_reference(out, ref_topk, vpos, vsc, limits)


@pytest.mark.parametrize("num_tokens", [384, 2048])
def test_prefill_single_cta_accuracy(num_tokens: int) -> None:
    """Prefill large-T single-CTA path (splits == 1) with causal limits across 2 requests."""
    device = torch.device("cuda")
    tokens_per_page = 64
    prefix_lens = [2048, 3072]
    q_per_req = num_tokens // 2
    seq_lens = [p + q_per_req for p in prefix_lens]
    cos_sin = _make_cos_sin(max(seq_lens) + 16, device)
    index_k_cache, page_table = _populate_paged_index_k(
        seq_lens=seq_lens,
        tokens_per_page=tokens_per_page,
        cos_sin=cos_sin,
        device=device,
        seed=501 + num_tokens,
    )

    q_pos_list: list[int] = []
    req_list: list[int] = []
    limits_list: list[int] = []
    for r, p in enumerate(prefix_lens):
        for j in range(q_per_req):
            q_pos_list.append(p + j)
            req_list.append(r)
            limits_list.append(p + j + 1)

    q_positions = torch.tensor(q_pos_list, dtype=torch.int64, device=device)
    q_packed, q_scale, weights = _make_q_and_weights(q_positions, cos_sin, device, seed=502 + num_tokens)
    row_requests = torch.tensor(req_list, dtype=torch.int32, device=device)
    row_causal_limits = torch.tensor(limits_list, dtype=torch.int32, device=device)
    cand_blocks = _make_candidate_blocks(
        limits_list,
        max_cand_blocks=512,
        device=device,
        unsorted=True,
        inject_invalid_ratio=0.05,
        seed=503 + num_tokens,
    )

    # Prefill T > 320 requires 0 workspace bytes (splits == 1).
    assert torch.ops.keel_deepseek_v41.indexer_c1_rescore_workspace_bytes(num_tokens, 512) == 0

    out = torch.full((num_tokens, INDEX_TOPK), -99, dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.indexer_c1_rescore(
        q_packed,
        q_scale,
        weights,
        index_k_cache,
        page_table,
        row_requests,
        row_causal_limits,
        cand_blocks,
        out,
        tokens_per_page,
        CANDIDATE_BLOCK_SIZE,
        None,
    )

    # Spot-check a broad slice of rows (all 384 for T=384, 64 strided rows for T=2048).
    check_idx = list(range(num_tokens)) if num_tokens <= 384 else list(range(0, num_tokens, 32))
    idx_t = torch.tensor(check_idx, dtype=torch.long, device=device)
    ref_topk, vpos, vsc = _reference_c1_rescore(
        q_quant=q_packed.index_select(0, idx_t),
        q_scale=q_scale.index_select(0, idx_t),
        weights=weights.index_select(0, idx_t),
        index_k_cache=index_k_cache,
        page_table=page_table,
        row_requests=row_requests.index_select(0, idx_t),
        row_causal_limits=row_causal_limits.index_select(0, idx_t),
        candidate_blocks=cand_blocks.index_select(0, idx_t),
        tokens_per_page=tokens_per_page,
    )
    _assert_rescore_matches_reference(
        out.index_select(0, idx_t),
        ref_topk,
        vpos,
        vsc,
        row_causal_limits.index_select(0, idx_t),
    )


def test_short_context_invalid_candidates_and_exact_ties() -> None:
    """Edge cases: causal_limit=0, <512 context, all -1 candidates, boundary partial block, and all-zero score ties."""
    device = torch.device("cuda")
    tokens_per_page = 64
    seq_lens = [1024, 512, 37, 1, 1024]
    cos_sin = _make_cos_sin(1050, device)
    index_k_cache, page_table = _populate_paged_index_k(
        seq_lens=seq_lens,
        tokens_per_page=tokens_per_page,
        cos_sin=cos_sin,
        device=device,
        seed=601,
    )

    # 6 rows covering all edge cases:
    # 0: causal_limit = 0
    # 1: causal_limit = 37 (5 blocks, last block has 5 tokens)
    # 2: causal_limit = 512 (exact 64 blocks = 512 tokens)
    # 3: causal_limit = 1024, all candidate_blocks = -1
    # 4: causal_limit = 1024, only 10 valid blocks interspersed with -1 and OOB blocks (80 tokens)
    # 5: causal_limit = 1024, 128 valid blocks, weights = 0 -> exact tie on all 1024 tokens -> must pick 0..511!
    T = 6
    q_positions = torch.tensor([0, 36, 511, 100, 500, 1023], dtype=torch.int64, device=device)
    q_packed, q_scale, weights = _make_q_and_weights(q_positions, cos_sin, device, seed=602)
    weights[5].zero_()  # Force all scores == 0.0f for deterministic tie-break check

    row_requests = torch.tensor([0, 2, 1, 0, 0, 4], dtype=torch.int32, device=device)
    row_causal_limits = torch.tensor([0, 37, 512, 1024, 1024, 1024], dtype=torch.int32, device=device)

    cand = torch.full((T, 256), -1, dtype=torch.int32, device=device)
    cand[0, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    cand[1, :7] = torch.tensor([4, 2, -1, 0, 3, 1, 99], dtype=torch.int32, device=device)
    cand[2, :64] = torch.arange(63, -1, -1, dtype=torch.int32, device=device)
    # row 3: stays all -1
    cand[4, [5, 19, 30, 44, 70, 88, 101, 150, 200, 255]] = torch.tensor(
        [127, 0, 15, 64, 63, 7, 8, 9, 100, 12], dtype=torch.int32, device=device
    )
    cand[4, [1, 2, 3]] = torch.tensor([128, 129, 999], dtype=torch.int32, device=device)  # OOB
    cand[5, :128] = torch.randperm(128, dtype=torch.int32, device=device)

    out = torch.full((T, INDEX_TOPK), -99, dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.indexer_c1_rescore(
        q_packed,
        q_scale,
        weights,
        index_k_cache,
        page_table,
        row_requests,
        row_causal_limits,
        cand,
        out,
        tokens_per_page,
        CANDIDATE_BLOCK_SIZE,
        None,
    )

    ref_topk, vpos, vsc = _reference_c1_rescore(
        q_quant=q_packed,
        q_scale=q_scale,
        weights=weights,
        index_k_cache=index_k_cache,
        page_table=page_table,
        row_requests=row_requests,
        row_causal_limits=row_causal_limits,
        candidate_blocks=cand,
        tokens_per_page=tokens_per_page,
    )
    _assert_rescore_matches_reference(out, ref_topk, vpos, vsc, row_causal_limits)
    # Exact tie row 5 must select exact [0, 1, ..., 511].
    assert torch.equal(out[5], torch.arange(INDEX_TOPK, dtype=torch.int32, device=device))


@pytest.mark.parametrize("batch_size", [1, 32, 256])
@pytest.mark.parametrize("pass_workspace", [True, False])
def test_cuda_graph_capture_and_replay_bit_exact(batch_size: int, pass_workspace: bool) -> None:
    """Verify 100% CUDA Graph capture-safety and bit-exact replay across Split-K and Single-CTA."""
    device = torch.device("cuda")
    tokens_per_page = 64
    seq_len = 2560
    cos_sin = _make_cos_sin(seq_len + 16, device)
    index_k_cache, page_table = _populate_paged_index_k(
        seq_lens=[seq_len],
        tokens_per_page=tokens_per_page,
        cos_sin=cos_sin,
        device=device,
        seed=701 + batch_size,
    )

    q_positions = torch.randint(1024, seq_len, (batch_size,), dtype=torch.int64, device=device)
    q_packed, q_scale, weights = _make_q_and_weights(q_positions, cos_sin, device, seed=702 + batch_size)
    row_requests = torch.zeros((batch_size,), dtype=torch.int32, device=device)
    limits_list = (q_positions + 1).cpu().tolist()
    row_causal_limits = torch.tensor(limits_list, dtype=torch.int32, device=device)
    cand_blocks = _make_candidate_blocks(
        limits_list,
        max_cand_blocks=2048,
        device=device,
        unsorted=True,
        seed=703 + batch_size,
    )

    ws_bytes = torch.ops.keel_deepseek_v41.indexer_c1_rescore_workspace_bytes(batch_size, 2048)
    workspace = (
        torch.empty((max(1, ws_bytes),), dtype=torch.uint8, device=device)
        if (pass_workspace and ws_bytes > 0)
        else None
    )

    eager_out = torch.empty((batch_size, INDEX_TOPK), dtype=torch.int32, device=device)
    graph_out = torch.empty((batch_size, INDEX_TOPK), dtype=torch.int32, device=device)

    # Eager baseline + caching-allocator warmup.
    torch.ops.keel_deepseek_v41.indexer_c1_rescore(
        q_packed,
        q_scale,
        weights,
        index_k_cache,
        page_table,
        row_requests,
        row_causal_limits,
        cand_blocks,
        eager_out,
        tokens_per_page,
        CANDIDATE_BLOCK_SIZE,
        workspace,
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        torch.ops.keel_deepseek_v41.indexer_c1_rescore(
            q_packed,
            q_scale,
            weights,
            index_k_cache,
            page_table,
            row_requests,
            row_causal_limits,
            cand_blocks,
            graph_out,
            tokens_per_page,
            CANDIDATE_BLOCK_SIZE,
            workspace,
        )

    graph_out.fill_(-77)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, eager_out), "CUDA Graph replay differed from eager output"

    # Replay a second time to verify statelessness (no stale workspace/cursor state).
    graph_out.fill_(-88)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(graph_out, eager_out), "Second CUDA Graph replay differed from eager output"


def _ref_e2m1_rn(y: torch.Tensor) -> torch.Tensor:
    a = y.abs()
    m = torch.zeros(y.shape, dtype=torch.uint8, device=y.device)
    m = torch.where((a > 0.25) & (a < 0.75), torch.full_like(m, 1), m)
    m = torch.where((a >= 0.75) & (a <= 1.25), torch.full_like(m, 2), m)
    m = torch.where((a > 1.25) & (a < 1.75), torch.full_like(m, 3), m)
    m = torch.where((a >= 1.75) & (a <= 2.5), torch.full_like(m, 4), m)
    m = torch.where((a > 2.5) & (a < 3.5), torch.full_like(m, 5), m)
    m = torch.where((a >= 3.5) & (a <= 5.0), torch.full_like(m, 6), m)
    m = torch.where(a > 5.0, torch.full_like(m, 7), m)
    return torch.where((y < 0.0) & (m != 0), m | 8, m)


def _ref_mxfp4_encode_128(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch reference matching vLLM indexer_k_store / fused_indexer_q MXFP4 codec."""
    orig = x_f32.shape[:-1]
    xg = x_f32.reshape(*orig, 4, 32)
    amax = xg.abs().amax(dim=-1).clamp_min(6.0 * (2.0**-126))
    log2_ratio = torch.ceil(torch.log2(amax * (1.0 / 6.0))).clamp(-126.0, 127.0)
    ue8m0 = (log2_ratio + 127.0).to(torch.uint8)
    inv_scale = torch.exp2(-log2_ratio).unsqueeze(-1)
    codes = _ref_e2m1_rn((xg * inv_scale).clamp(-6.0, 6.0))
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    packed = (lo | (hi << 4)).reshape(*orig, 64)
    return packed, ue8m0


@pytest.mark.parametrize("T", [16, 128])
def test_mxfp4_q_k_quant_layout_exact(T: int) -> None:
    """Verify SM90a Q/K MXFP4 kernels match vLLM's planar 68B cache & Q layout bit-for-bit."""
    device = torch.device("cuda")
    tokens_per_page = 64
    cos_sin = _make_cos_sin(max(128, T + 16), device)
    gen = torch.Generator(device=device)
    gen.manual_seed(808 + T)

    positions = torch.arange(T, dtype=torch.int64, device=device)
    # 1. Verify Q rope + MXFP4 quant + weight fold.
    q_bf16 = torch.randn((T, INDEX_HEADS, INDEX_HEAD_DIM), generator=gen, device=device, dtype=torch.bfloat16)
    w_bf16 = torch.randn((T, INDEX_HEADS), generator=gen, device=device, dtype=torch.bfloat16)
    sm_scale = INDEX_HEAD_DIM**-0.5
    hd_scale = INDEX_HEADS**-0.5
    q_packed, q_scale, w_out = torch.ops.keel_deepseek_v41.indexer_q_rope_mxfp4_quant(
        positions, q_bf16, cos_sin, w_bf16, sm_scale, hd_scale
    )

    q_f = q_bf16.float().clone()
    cs = cos_sin[positions]  # [T, 64]
    cos = cs[:, :32].unsqueeze(1)
    sin = cs[:, 32:].unsqueeze(1)
    even = q_f[..., 64::2]
    odd = q_f[..., 65::2]
    r_even = (even * cos - odd * sin).to(torch.bfloat16).float()
    r_odd = (odd * cos + even * sin).to(torch.bfloat16).float()
    q_f[..., 64::2] = r_even
    q_f[..., 65::2] = r_odd
    ref_qp, ref_qs = _ref_mxfp4_encode_128(q_f)
    ref_w = w_bf16.float() * sm_scale * hd_scale

    assert torch.equal(q_packed, ref_qp)
    assert torch.equal(q_scale.view(torch.uint8).reshape(T, INDEX_HEADS, 4), ref_qs)
    assert torch.allclose(w_out, ref_w, atol=1e-6, rtol=1e-6)

    # 2. Verify K rmsnorm + rope + MXFP4 store into planar [num_pages, P, 68] layout.
    k_pre = torch.randn((T, INDEX_HEAD_DIM), generator=gen, device=device, dtype=torch.bfloat16)
    rms_w = torch.randn((INDEX_HEAD_DIM,), generator=gen, device=device, dtype=torch.bfloat16)
    n_pages = (T + tokens_per_page - 1) // tokens_per_page + 2
    k_cache = torch.zeros((n_pages, tokens_per_page, INDEX_K_ROW_BYTES), dtype=torch.uint8, device=device)
    slots = torch.tensor([tokens_per_page + i for i in range(T)], dtype=torch.int64, device=device)
    torch.ops.keel_deepseek_v41.indexer_k_norm_rope_mxfp4_store(
        k_pre, positions, cos_sin, rms_w, 1e-6, k_cache, slots, 1
    )

    kf = k_pre.float()
    var = kf.pow(2).mean(dim=-1, keepdim=True)
    kn = (kf * torch.rsqrt(var + 1e-6) * rms_w.float()).to(torch.bfloat16).float()
    ke = kn[:, 64::2].clone()
    ko = kn[:, 65::2].clone()
    kn[:, 64::2] = (ke * cs[:, :32] - ko * cs[:, 32:]).to(torch.bfloat16).float()
    kn[:, 65::2] = (ko * cs[:, :32] + ke * cs[:, 32:]).to(torch.bfloat16).float()
    ref_kp, ref_ks = _ref_mxfp4_encode_128(kn)

    for i in range(T):
        pg = 1 + i // tokens_per_page
        off = i % tokens_per_page
        page_bytes = k_cache[pg].reshape(-1)
        assert torch.equal(page_bytes[off * 64 : (off + 1) * 64], ref_kp[i])
        assert torch.equal(
            page_bytes[tokens_per_page * 64 + off * 4 : tokens_per_page * 64 + (off + 1) * 4],
            ref_ks[i],
        )


@pytest.mark.parametrize("is_source", [False, True])
@pytest.mark.parametrize("batch_size", [1, 32, 128, 160])
def test_indexer_full_scan_o1_workspace_and_packed_outputs(is_source: bool, batch_size: int) -> None:
    """Verify O(1)-in-context workspace bound and fused packed (positions, counts) parity."""
    device = torch.device("cuda")
    max_cand = 2048 if is_source else 0
    ws_32k = torch.ops.keel_deepseek_v41.indexer_full_scan_workspace_bytes(batch_size, 32768, max_cand)
    ws_128k = torch.ops.keel_deepseek_v41.indexer_full_scan_workspace_bytes(batch_size, 131072, max_cand)
    ws_1m = torch.ops.keel_deepseek_v41.indexer_full_scan_workspace_bytes(batch_size, 1048576, max_cand)
    assert ws_1m <= max(ws_32k, ws_128k, 16 * 1024 * 1024)
    assert ws_1m == ws_128k or ws_1m <= 16 * 1024 * 1024

    tokens_per_page = 64
    seq_len = 2560
    cos_sin = _make_cos_sin(seq_len + 16, device)
    index_k_cache, page_table = _populate_paged_index_k(
        seq_lens=[seq_len],
        tokens_per_page=tokens_per_page,
        cos_sin=cos_sin,
        device=device,
        seed=901 + batch_size,
    )
    q_positions = torch.randint(128, seq_len, (batch_size,), dtype=torch.int64, device=device)
    q_packed, q_scale, weights = _make_q_and_weights(q_positions, cos_sin, device, seed=902 + batch_size)
    row_requests = torch.zeros((batch_size,), dtype=torch.int32, device=device)
    row_causal_limits = (q_positions + 1).to(torch.int32)
    topk_out = torch.full((batch_size, INDEX_TOPK), -99, dtype=torch.int32, device=device)
    packed_pos = torch.full((batch_size, INDEX_TOPK), -99, dtype=torch.int32, device=device)
    packed_cnt = torch.full((batch_size,), -99, dtype=torch.int32, device=device)
    cand_out = torch.full((batch_size, 2048), -99, dtype=torch.int32, device=device) if is_source else None
    ws_bytes = torch.ops.keel_deepseek_v41.indexer_full_scan_workspace_bytes(batch_size, seq_len, max_cand)
    ws = torch.empty((max(256, ws_bytes),), dtype=torch.uint8, device=device) if ws_bytes > 0 else None

    torch.ops.keel_deepseek_v41.indexer_full_scan(
        q_packed,
        q_scale,
        weights,
        index_k_cache,
        page_table,
        row_requests,
        row_causal_limits,
        topk_out,
        cand_out,
        tokens_per_page,
        CANDIDATE_BLOCK_SIZE,
        seq_len,
        ws,
        packed_pos,
        packed_cnt,
    )
    ref_pos = topk_out.clamp_min(0)
    ref_cnt = (topk_out >= 0).sum(dim=-1, dtype=torch.int32)
    assert torch.equal(packed_pos, ref_pos)
    assert torch.equal(packed_cnt, ref_cnt)
