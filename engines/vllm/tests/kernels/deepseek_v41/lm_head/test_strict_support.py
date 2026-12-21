# SPDX-License-Identifier: Apache-2.0
"""Strict GPU and TP4 tests for DEEPSEEK_V41 LM Head constraint semantics.

Covers:
1. Strict empty-row local argmax and topk_lse: empty local support (from grammar,
   static ban, dynamic ban, or their intersection) always emits (-inf, -1) and never
   falls back to ignoring grammar or bans across small-T, Swap-AB, Normal-AB C1/C2.
2. Global banned_bitmask [total_vocab/32] vs legacy local [W/32] size detection:
   shard-local main reads (aligned and unaligned vocab_begin) with global forced
   validation agreeing across TP ranks, plus conservative non-owner fallback for
   legacy local-only bitmasks.
3. All-forced fast exit with inactive padding rows when any_unforced_row_dev == 0,
   verified with NaN sentinels in x across small-T, WGMMA argmax, forward, and
   topk_lse, plus single invalidated forced row compaction and mixed batches when
   any_unforced_row_dev == 1.
4. Full-vocab static-ban and grammar row indexing (bitmask_per_row True/False,
   bitmask_is_sharded True/False, row_requests with padding -1).
5. 4-GPU TP4 NVLink HX consensus and CUDA Graph replay toggling forced/unforced.
"""

from __future__ import annotations

import os
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.keel.models.deepseek_v41 import ops

pytestmark = pytest.mark.gpu

VOCAB = 129280
HIDDEN = 5120
TP4 = 4
W_TP4 = VOCAB // TP4  # 32320
LOCAL_WORDS_TP4 = (W_TP4 + 31) // 32  # 1010
GLOBAL_WORDS = (VOCAB + 31) // 32  # 4040

HAS_CUDA = torch.cuda.is_available()
HAS_NATIVE = (
    HAS_CUDA
    and ops.has_native_ops()
    and ops.has_native_lm_head_local_argmax()
    and ops.has_native_rmsnorm_lm_head_local_argmax()
)


def _wait_gpu_ready(device: torch.device) -> None:
    _ = torch.empty((1,), device=device)
    torch.cuda.synchronize(device)


def _set_bit(mask: torch.Tensor, bit: int) -> None:
    mask[bit >> 5] |= 1 << (bit & 31)


def _make_global_ban_mask(
    banned_ids: list[int], total_vocab: int, device: torch.device
) -> torch.Tensor:
    words = (total_vocab + 31) // 32
    bm = torch.zeros((words,), dtype=torch.int32)
    for tok in banned_ids:
        if 0 <= tok < total_vocab:
            bm[tok >> 5] |= 1 << (tok & 31)
    return bm.to(device)


def _make_local_ban_mask(
    banned_ids: list[int], vocab_begin: int, width: int, device: torch.device
) -> torch.Tensor:
    words = (width + 31) // 32
    bm = torch.zeros((words,), dtype=torch.int32)
    for tok in banned_ids:
        lv = tok - vocab_begin
        if 0 <= lv < width:
            bm[lv >> 5] |= 1 << (lv & 31)
    return bm.to(device)


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
@pytest.mark.parametrize("t_rows", [1, 5, 16, 20, 40, 128, 256])
def test_strict_empty_row_never_falls_back(t_rows: int) -> None:
    """Empty local support must always produce (-inf, -1) across all head kernels."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    W = W_TP4
    v_beg = W_TP4  # rank 1 shard
    gen = torch.Generator(device=device).manual_seed(1000 + t_rows)
    x = (
        torch.randn(
            (t_rows, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.25
    )
    norm_w = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
    w_head = (
        torch.randn((W, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.05
    )

    # Case A: All-zero grammar bitmask (finite logits exist, must NOT fallback).
    gm_zero = torch.zeros((t_rows, LOCAL_WORDS_TP4), dtype=torch.int32, device=device)
    ga_on = torch.ones((t_rows,), dtype=torch.uint8, device=device)
    for vals, ids in (
        ops.lm_head_local_argmax(
            x, w_head, vocab_begin=v_beg, grammar_bitmask=gm_zero, grammar_active=ga_on
        ),
        ops.rmsnorm_lm_head_local_argmax(
            x,
            norm_w,
            1e-6,
            w_head,
            vocab_begin=v_beg,
            grammar_bitmask=gm_zero,
            grammar_active=ga_on,
        ),
    ):
        assert torch.all(torch.isneginf(vals)), f"T={t_rows} grammar empty vals={vals}"
        assert torch.all(ids == -1), f"T={t_rows} grammar empty ids={ids}"

    # Case B: All-banned static banned_bitmask (both local [W/32] and global [V/32]).
    all_ban_local = torch.full((LOCAL_WORDS_TP4,), -1, dtype=torch.int32, device=device)
    all_ban_global = torch.full((GLOBAL_WORDS,), -1, dtype=torch.int32, device=device)
    for bm_tag, bm in (("local", all_ban_local), ("global", all_ban_global)):
        for vals, ids in (
            ops.lm_head_local_argmax(x, w_head, vocab_begin=v_beg, banned_bitmask=bm),
            ops.rmsnorm_lm_head_local_argmax(
                x, norm_w, 1e-6, w_head, vocab_begin=v_beg, banned_bitmask=bm
            ),
        ):
            assert torch.all(torch.isneginf(vals)), (
                f"T={t_rows} {bm_tag} ban vals={vals}"
            )
            assert torch.all(ids == -1), f"T={t_rows} {bm_tag} ban ids={ids}"

    # Case C: Grammar allows 2 tokens per row, both banned by dynamic_banned_tokens.
    gm_two = torch.zeros((t_rows, LOCAL_WORDS_TP4), dtype=torch.int32, device=device)
    gm_two[:, 0] = (1 << 3) | (1 << 11)
    dban = torch.full((t_rows, 4), -1, dtype=torch.int32, device=device)
    dban[:, 0] = v_beg + 3
    dban[:, 1] = v_beg + 11
    vals, ids = ops.lm_head_local_argmax(
        x,
        w_head,
        vocab_begin=v_beg,
        grammar_bitmask=gm_two,
        grammar_active=ga_on,
        dynamic_banned_tokens=dban,
    )
    assert torch.all(torch.isneginf(vals))
    assert torch.all(ids == -1)

    # Case D: Grammar allows 2 tokens, both statically banned via global banned_bitmask.
    gban_two = _make_global_ban_mask([v_beg + 3, v_beg + 11], VOCAB, device)
    vals, ids = ops.lm_head_local_argmax(
        x,
        w_head,
        vocab_begin=v_beg,
        banned_bitmask=gban_two,
        grammar_bitmask=gm_two,
        grammar_active=ga_on,
    )
    assert torch.all(torch.isneginf(vals))
    assert torch.all(ids == -1)

    # Case E: Mixed empty and non-empty rows (even empty, odd allows v_beg + 7).
    if t_rows >= 2:
        gm_mix = torch.zeros(
            (t_rows, LOCAL_WORDS_TP4), dtype=torch.int32, device=device
        )
        gm_mix[1::2, 0] = 1 << 7
        ref_logits = ops.lm_head_forward(x, w_head)
        vals, ids = ops.lm_head_local_argmax(
            x, w_head, vocab_begin=v_beg, grammar_bitmask=gm_mix, grammar_active=ga_on
        )
        assert torch.all(torch.isneginf(vals[0::2]))
        assert torch.all(ids[0::2] == -1)
        assert torch.all(ids[1::2] == v_beg + 7)
        assert (vals[1::2] - ref_logits[1::2, 7]).abs().max().item() < 1e-4

        # Also check topk_lse strict empty rows and global banned_bitmask.
        tk_v, tk_i, lse_m, lse_s = ops.lm_head_local_topk_lse(
            x,
            w_head,
            top_k=4,
            vocab_begin=v_beg,
            banned_bitmask=gban_two,
            grammar_bitmask=gm_mix,
            grammar_active=ga_on,
        )
        assert torch.all(torch.isneginf(tk_v[0::2]))
        assert torch.all(tk_i[0::2] == -1)
        assert torch.all(torch.isneginf(lse_m[0::2]))
        assert torch.all(lse_s[0::2] == 0.0)
        assert torch.all(tk_i[1::2, 0] == v_beg + 7)
        assert torch.all(tk_i[1::2, 1:] == -1)


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
@pytest.mark.parametrize("t_rows", [5, 20, 128])
@pytest.mark.parametrize("vocab_begin", [W_TP4, 2 * W_TP4 + 13])
def test_global_banned_bitmask_and_grammar_indexing(
    t_rows: int, vocab_begin: int
) -> None:
    """Verify global banned_bitmask shard reads and grammar row indexing."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    W = 4096
    total_vocab = 129280
    gen = torch.Generator(device=device).manual_seed(2026 + t_rows + vocab_begin)
    x = (
        torch.randn(
            (t_rows, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen
        )
        * 0.25
    )
    w_head = (
        torch.randn((W, HIDDEN), dtype=torch.bfloat16, device=device, generator=gen)
        * 0.05
    )

    ref_logits = ops.lm_head_forward(x, w_head)

    # Pick top-3 local tokens per row and ban top-1 & top-2 via GLOBAL banned_bitmask.
    top3_local = ref_logits.topk(3, dim=-1).indices
    ban_globals = sorted(
        {vocab_begin + int(tok) for tok in top3_local[:, :2].reshape(-1).tolist()}
    )
    # Also add remote-shard bans outside [vocab_begin, vocab_begin + W).
    ban_globals.extend([0, 7, total_vocab - 1])
    gban = _make_global_ban_mask(ban_globals, total_vocab, device)

    vals, ids = torch.ops.keel_deepseek_v41.lm_head_local_argmax(
        x,
        w_head,
        vocab_begin,
        None,
        None,
        gban,
        None,
        True,
        True,
        None,
        None,
        None,
        None,
        None,
        total_vocab,
    )
    ref_masked = ref_logits.clone()
    for gtok in ban_globals:
        lv = gtok - vocab_begin
        if 0 <= lv < W:
            ref_masked[:, lv] = float("-inf")
    exp_vals, exp_local = ref_masked.max(dim=-1)
    assert torch.equal(ids, exp_local.to(torch.int32) + vocab_begin)
    assert (vals - exp_vals).abs().max().item() < 1e-4

    # bitmask_per_row=False + bitmask_is_sharded=False (full-vocab) + row_requests.
    num_reqs = 3
    row_reqs = torch.tensor(
        [r % num_reqs for r in range(t_rows)], dtype=torch.int32, device=device
    )
    full_gm = torch.zeros((num_reqs, GLOBAL_WORDS), dtype=torch.int32, device=device)
    req_allowed_local = [[10, 50, 200], [11, 77, 300], [12, 99, 400]]
    for r in range(num_reqs):
        for lv in req_allowed_local[r]:
            gtok = vocab_begin + lv
            full_gm[r, gtok >> 5] |= 1 << (gtok & 31)
    ga_req = torch.tensor(
        [1, 1, 0], dtype=torch.uint8, device=device
    )  # req 2 unconstrained!
    dban_req = torch.full((num_reqs, 4), -1, dtype=torch.int32, device=device)
    dban_req[0, 0] = vocab_begin + 50
    dban_req[1, 0] = vocab_begin + 77

    vals2, ids2 = torch.ops.keel_deepseek_v41.lm_head_local_argmax(
        x,
        w_head,
        vocab_begin,
        None,
        None,
        gban,
        full_gm,
        False,  # bitmask_is_sharded=False (full-vocab!)
        False,  # bitmask_per_row=False (per-request via row_requests!)
        ga_req,
        dban_req,
        row_reqs,
        None,
        None,
        total_vocab,
    )
    for t in range(t_rows):
        r = int(row_reqs[t].item())
        row_scores = ref_masked[t].clone()
        if r == 0:
            row_scores[50] = float("-inf")
        elif r == 1:
            row_scores[77] = float("-inf")
        if ga_req[r].item() != 0:
            keep = torch.zeros((W,), dtype=torch.bool, device=device)
            for lv in req_allowed_local[r]:
                keep[lv] = True
            row_scores[~keep] = float("-inf")
        ev, el = row_scores.max(dim=-1)
        if torch.isneginf(ev):
            assert torch.isneginf(vals2[t]) and ids2[t].item() == -1
        else:
            assert ids2[t].item() == vocab_begin + int(el.item()), f"t={t} r={r}"
            assert abs(float(vals2[t].item()) - float(ev.item())) < 1e-4

    # bitmask_per_row=True + row_requests (Verify layout: grammar/row, dban/req).
    per_row_gm = torch.zeros((t_rows, GLOBAL_WORDS), dtype=torch.int32, device=device)
    ga_row = torch.ones((t_rows,), dtype=torch.uint8, device=device)
    for t in range(t_rows):
        if t % 4 == 3:
            ga_row[t] = 0
        else:
            for lv in (15 + t, 60 + t, 120 + t):
                gtok = vocab_begin + lv
                per_row_gm[t, gtok >> 5] |= 1 << (gtok & 31)
    vals3, ids3 = torch.ops.keel_deepseek_v41.lm_head_local_argmax(
        x,
        w_head,
        vocab_begin,
        None,
        None,
        gban,
        per_row_gm,
        False,
        True,
        ga_row,
        dban_req,
        row_reqs,
        None,
        None,
        total_vocab,
    )
    for t in range(t_rows):
        r = int(row_reqs[t].item())
        row_scores = ref_masked[t].clone()
        if r == 0:
            row_scores[50] = float("-inf")
        elif r == 1:
            row_scores[77] = float("-inf")
        if ga_row[t].item() != 0:
            keep = torch.zeros((W,), dtype=torch.bool, device=device)
            for lv in (15 + t, 60 + t, 120 + t):
                keep[lv] = True
            row_scores[~keep] = float("-inf")
        ev, el = row_scores.max(dim=-1)
        if torch.isneginf(ev):
            assert torch.isneginf(vals3[t]) and ids3[t].item() == -1
        else:
            assert ids3[t].item() == vocab_begin + int(el.item()), f"per_row t={t}"
            assert abs(float(vals3[t].item()) - float(ev.item())) < 1e-4


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
@pytest.mark.parametrize(
    "t_bucket,t_live", [(16, 5), (40, 10), (128, 15), (256, 20), (320, 25)]
)
def test_all_forced_exit_with_inactive_padding(t_bucket: int, t_live: int) -> None:
    """Skip projection when any_unforced_row_dev == 0 and padding is inactive."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    W = W_TP4
    v_beg = W_TP4  # rank 1 shard [32320, 64640)
    # NaN x proves zero projection happened!
    x_nan = torch.full(
        (t_bucket, HIDDEN), float("nan"), dtype=torch.bfloat16, device=device
    )
    norm_w = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
    w_head = torch.zeros((W, HIDDEN), dtype=torch.bfloat16, device=device)
    w_head[100, :10] = 1.0

    ga = torch.zeros((t_bucket,), dtype=torch.uint8, device=device)
    ga[:t_live] = 1
    ft = torch.full((t_bucket,), -1, dtype=torch.int32, device=device)
    # Mix local-owned (v_beg + 7) and remote-owned (42) forced tokens across live rows.
    for r in range(t_live):
        ft[r] = (v_beg + 7) if (r % 2 == 0) else 42
    row_reqs = torch.full((t_bucket,), -1, dtype=torch.int32, device=device)
    row_reqs[:t_live] = torch.arange(t_live, dtype=torch.int32, device=device) // 5
    au_zero = torch.zeros((1,), dtype=torch.int32, device=device)
    # Global banned_bitmask banning unrelated tokens (neither v_beg+7 nor 42).
    gban = _make_global_ban_mask([1, 2, v_beg + 99], VOCAB, device)

    # 1. rmsnorm_lm_head_local_argmax & lm_head_local_argmax
    for vals, ids in (
        ops.lm_head_local_argmax(
            x_nan,
            w_head,
            vocab_begin=v_beg,
            banned_bitmask=gban,
            grammar_active=ga,
            row_requests=row_reqs,
            forced_tokens=ft,
            any_unforced_row_dev=au_zero,
        ),
        ops.rmsnorm_lm_head_local_argmax(
            x_nan,
            norm_w,
            1e-6,
            w_head,
            vocab_begin=v_beg,
            banned_bitmask=gban,
            grammar_active=ga,
            row_requests=row_reqs,
            forced_tokens=ft,
            any_unforced_row_dev=au_zero,
        ),
    ):
        assert not torch.isnan(vals).any(), f"T={t_bucket} projected NaN x!"
        for r in range(t_live):
            if r % 2 == 0:
                assert vals[r].item() == pytest.approx(torch.finfo(torch.float32).max)
                assert ids[r].item() == v_beg + 7
            else:
                assert torch.isneginf(vals[r]) and ids[r].item() == -1
        assert torch.all(torch.isneginf(vals[t_live:]))
        assert torch.all(ids[t_live:] == -1)

    # 2. lm_head_forward & rmsnorm_lm_head must leave sentinel out untouched!
    sentinel = torch.full((t_bucket, W), 123.0, dtype=torch.float32, device=device)
    ops.lm_head_forward(
        x_nan,
        w_head,
        out=sentinel,
        forced_tokens=ft,
        any_unforced_row_dev=au_zero,
        grammar_active=ga,
        row_requests=row_reqs,
    )
    assert torch.all(sentinel == 123.0), f"T={t_bucket} lm_head_forward did not skip!"
    ops.rmsnorm_lm_head(
        x_nan,
        norm_w,
        1e-6,
        w_head,
        out=sentinel,
        forced_tokens=ft,
        any_unforced_row_dev=au_zero,
        grammar_active=ga,
        row_requests=row_reqs,
    )
    assert torch.all(sentinel == 123.0), f"T={t_bucket} rmsnorm_lm_head did not skip!"

    # 3. topk_lse skips projection and emits exact forced / empty padding rows!
    tk_v, tk_i, lse_m, lse_s = ops.rmsnorm_lm_head_local_topk_lse(
        x_nan,
        norm_w,
        1e-6,
        w_head,
        top_k=4,
        vocab_begin=v_beg,
        banned_bitmask=gban,
        grammar_active=ga,
        row_requests=row_reqs,
        forced_tokens=ft,
        any_unforced_row_dev=au_zero,
    )
    assert not torch.isnan(tk_v).any() and not torch.isnan(lse_m).any()
    assert torch.all(torch.isneginf(tk_v[t_live:]))
    assert torch.all(tk_i[t_live:] == -1)
    assert torch.all(torch.isneginf(lse_m[t_live:]))
    assert torch.all(lse_s[t_live:] == 0.0)
    assert tk_i[0, 0].item() == v_beg + 7 and lse_s[0].item() == 1.0
    assert tk_i[1, 0].item() == -1 and lse_s[1].item() == 0.0

    # 4. Single live row (row 2) has statically banned forced token with au=0:
    #    ONLY row 2 is projected (finite x on row 2, NaN everywhere else!).
    x_one_valid = x_nan.clone()
    x_one_valid[2] = 1.0
    gban_row2 = _make_global_ban_mask([v_beg + 7], VOCAB, device)
    ft_one_ban = ft.clone()
    ft_one_ban[:t_live] = 42  # valid remote forced token for all other live rows
    ft_one_ban[2] = v_beg + 7  # banned!
    vals_b, ids_b = ops.rmsnorm_lm_head_local_argmax(
        x_one_valid,
        norm_w,
        0.0,
        w_head,
        vocab_begin=v_beg,
        banned_bitmask=gban_row2,
        grammar_active=ga,
        row_requests=row_reqs,
        forced_tokens=ft_one_ban,
        any_unforced_row_dev=au_zero,
    )
    assert not torch.isnan(vals_b).any(), f"T={t_bucket} projected NaN on skipped row!"
    assert ids_b[2].item() == v_beg + 100 and abs(vals_b[2].item() - 10.0) < 1e-2
    for r in range(t_live):
        if r != 2:
            assert torch.isneginf(vals_b[r]) and ids_b[r].item() == -1
    assert torch.all(torch.isneginf(vals_b[t_live:]))
    assert torch.all(ids_b[t_live:] == -1)

    # 5. With any_unforced_row_dev == 1, an inactive unconstrained row MUST project!
    x_ones = torch.ones((t_bucket, HIDDEN), dtype=torch.bfloat16, device=device)
    au_one = torch.ones((1,), dtype=torch.int32, device=device)
    ga_mix = ga.clone()
    ga_mix[1] = 0  # row 1 unconstrained live!
    ft_mix = ft.clone()
    ft_mix[1] = -1
    vals_m, ids_m = ops.rmsnorm_lm_head_local_argmax(
        x_ones,
        norm_w,
        0.0,
        w_head,
        vocab_begin=v_beg,
        banned_bitmask=gban,
        grammar_active=ga_mix,
        row_requests=row_reqs,
        forced_tokens=ft_mix,
        any_unforced_row_dev=au_one,
    )
    assert ids_m[0].item() == v_beg + 7
    assert ids_m[1].item() == v_beg + 100 and abs(vals_m[1].item() - 10.0) < 1e-2


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
@pytest.mark.parametrize("t_rows", [8, 32])
def test_custom_total_vocab_size_detection_and_strided_padding(t_rows: int) -> None:
    """Verify custom total_vocab ban detection, strided layout, and req=-1 padding."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    total_vocab = 16384
    W = 4096
    v_beg = 4096  # rank 1 of custom TP4
    norm_w = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
    w_head = torch.zeros((W, HIDDEN), dtype=torch.bfloat16, device=device)
    w_head[25, :12] = 1.0

    # Global [512] bans unrelated tok 100 -> non-owner skips NaN x for tok 12000.
    gban = _make_global_ban_mask([100, v_beg + 3], total_vocab, device)
    x_nan = torch.full(
        (t_rows, HIDDEN), float("nan"), dtype=torch.bfloat16, device=device
    )
    row_reqs = torch.full((t_rows,), -1, dtype=torch.int32, device=device)
    t_live = t_rows // 2
    row_reqs[:t_live] = torch.arange(t_live, dtype=torch.int32, device=device)
    ft = torch.full((t_rows,), -1, dtype=torch.int32, device=device)
    ft[:t_live] = 12000  # remote rank 2, valid in [0, 16384), unbanned in gban
    au_zero = torch.zeros((1,), dtype=torch.int32, device=device)

    # grammar_active=None; padding signaled via row_requests=-1 with au=0.
    vals, ids = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_argmax(
        x_nan,
        norm_w,
        0.0,
        w_head,
        v_beg,
        None,
        None,
        0,
        0,
        gban,
        None,
        True,
        True,
        None,
        None,
        row_reqs,
        ft,
        au_zero,
        total_vocab,
    )
    assert not torch.isnan(vals).any()
    assert torch.all(torch.isneginf(vals))
    assert torch.all(ids == -1)

    # Legacy local [128] cannot validate remote 12000 -> non-owner projects!
    lban = _make_local_ban_mask([v_beg + 3], v_beg, W, device)
    x_ones = torch.ones((t_rows, HIDDEN), dtype=torch.bfloat16, device=device)
    vals_l, ids_l = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_argmax(
        x_ones,
        norm_w,
        0.0,
        w_head,
        v_beg,
        None,
        None,
        0,
        0,
        lban,
        None,
        True,
        True,
        None,
        None,
        row_reqs,
        ft,
        au_zero,
        total_vocab,
    )
    assert torch.all(ids_l[:t_live] == v_beg + 25)
    assert torch.all(torch.isneginf(vals_l[t_live:])) and torch.all(
        ids_l[t_live:] == -1
    )

    # Strided (block_size=5, active_steps=4): T_in = (t_rows // 4) * 5 -> T_out = t_rows
    n_blocks = t_rows // 4
    x_strided = torch.full(
        (n_blocks * 5, HIDDEN), float("nan"), dtype=torch.bfloat16, device=device
    )
    ga_strided = torch.zeros((t_rows,), dtype=torch.uint8, device=device)
    ga_strided[:t_live] = 1
    ft_strided = torch.full((t_rows,), -1, dtype=torch.int32, device=device)
    ft_strided[:t_live] = v_beg + 25  # local owned, unbanned
    vals_s, ids_s = torch.ops.keel_deepseek_v41.rmsnorm_lm_head_local_argmax(
        x_strided,
        norm_w,
        0.0,
        w_head,
        v_beg,
        None,
        None,
        5,
        4,
        gban,
        None,
        True,
        True,
        ga_strided,
        None,
        None,
        ft_strided,
        au_zero,
        total_vocab,
    )
    assert not torch.isnan(vals_s).any()
    assert torch.all(ids_s[:t_live] == v_beg + 25)
    assert torch.all(torch.isneginf(vals_s[t_live:])) and torch.all(
        ids_s[t_live:] == -1
    )


def _tp4_strict_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    _wait_gpu_ready(device)
    time.sleep(0.2)

    dist.init_process_group(backend="gloo", rank=rank, world_size=TP4)
    hx = -1
    try:
        torch.ops.keel_deepseek_v41.lm_head_prepare()
        hx = torch.ops.keel_deepseek_v41.hx_create(rank, TP4, 256, True)
        blob = torch.ops.keel_deepseek_v41.hx_export_blob(hx).cpu()
        all_blobs = [torch.empty_like(blob) for _ in range(TP4)]
        dist.all_gather(all_blobs, blob)
        torch.ops.keel_deepseek_v41.hx_import_blobs(hx, torch.cat(all_blobs, dim=0))
        dist.barrier()
        torch.ops.keel_deepseek_v41.hx_prepare(hx)
        dist.barrier()

        v_beg = rank * W_TP4
        norm_w = torch.ones((HIDDEN,), dtype=torch.bfloat16, device=device)
        w_local = torch.zeros((W_TP4, HIDDEN), dtype=torch.bfloat16, device=device)
        if rank == 0:
            w_local[15, :20] = 1.0  # score 20.0
        elif rank == 1:
            w_local[42, :15] = 1.0  # score 15.0
        elif rank == 2:
            w_local[8, :10] = 1.0  # score 10.0
        elif rank == 3:
            w_local[99, :18] = 1.0  # score 18.0

        for T_head in (5, 20, 128):
            B_h = T_head // 5
            T_live = B_h * 5
            x_ones = torch.ones((T_head, HIDDEN), dtype=torch.bfloat16, device=device)
            x_nan = torch.full(
                (T_head, HIDDEN), float("nan"), dtype=torch.bfloat16, device=device
            )
            qspans = torch.tensor(
                [[b * 5, 5, 0] for b in range(B_h)], dtype=torch.int32, device=device
            )
            req_cnt = torch.tensor([B_h], dtype=torch.int32, device=device)
            ctr = torch.zeros((B_h,), dtype=torch.int64, device=device)
            acc = torch.empty((B_h,), dtype=torch.int32, device=device)
            tok = torch.empty((B_h,), dtype=torch.int32, device=device)

            # 1. Global ban: unbanned forced tok -> all 4 ranks agree & skip x_nan!
            gban_other = _make_global_ban_mask([15, 3 * W_TP4 + 99], VOCAB, device)
            ga_pad = torch.zeros((T_head,), dtype=torch.uint8, device=device)
            ga_pad[:T_live] = 1
            ft_valid = torch.full((T_head,), -1, dtype=torch.int32, device=device)
            ft_valid[:T_live] = W_TP4 + 42  # owned by rank 1, NOT banned!
            au_zero = torch.zeros((1,), dtype=torch.int32, device=device)

            vals, ids = ops.rmsnorm_lm_head_local_argmax(
                x_nan,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                banned_bitmask=gban_other,
                grammar_active=ga_pad,
                forced_tokens=ft_valid,
                any_unforced_row_dev=au_zero,
            )
            assert not torch.isnan(vals).any(), (
                f"rank={rank} T={T_head} projected x_nan!"
            )
            if rank == 1:
                assert torch.all(ids[:T_live] == W_TP4 + 42)
            else:
                assert torch.all(ids[:T_live] == -1) and torch.all(
                    torch.isneginf(vals[:T_live])
                )
            if T_live < T_head:
                assert torch.all(ids[T_live:] == -1) and torch.all(
                    torch.isneginf(vals[T_live:])
                )

            drafts = torch.full((B_h, 5), W_TP4 + 42, dtype=torch.int32, device=device)
            torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
                hx, TP4, vals, ids, qspans, drafts, req_cnt, ctr, acc, tok
            )
            torch.cuda.synchronize(device)
            assert acc.cpu().tolist() == [4] * B_h
            assert tok.cpu().tolist() == [W_TP4 + 42] * B_h

            # 2. Global ban bans forced tok W+42 -> all 4 ranks agree invalid & project!
            #    Also ban rank 0 tok 15 -> rank 3 tok 3*W+99 (18.0) must win!
            gban_ft = _make_global_ban_mask([15, W_TP4 + 42], VOCAB, device)
            vals2, ids2 = ops.rmsnorm_lm_head_local_argmax(
                x_ones,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                banned_bitmask=gban_ft,
                grammar_active=ga_pad,
                forced_tokens=ft_valid,
                any_unforced_row_dev=au_zero,
            )
            drafts2 = torch.full(
                (B_h, 5), 3 * W_TP4 + 99, dtype=torch.int32, device=device
            )
            torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
                hx, TP4, vals2, ids2, qspans, drafts2, req_cnt, ctr, acc, tok
            )
            torch.cuda.synchronize(device)
            assert acc.cpu().tolist() == [4] * B_h
            assert tok.cpu().tolist() == [3 * W_TP4 + 99] * B_h

            # 3. Legacy local ban [W/32] bans W+42 on rank 1 -> non-owners project,
            #    conservatively project, global winner is rank 0 tok 15 (20.0)!
            lban = _make_local_ban_mask([W_TP4 + 42], v_beg, W_TP4, device)
            vals3, ids3 = ops.rmsnorm_lm_head_local_argmax(
                x_ones,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                banned_bitmask=lban,
                grammar_active=ga_pad,
                forced_tokens=ft_valid,
                any_unforced_row_dev=au_zero,
            )
            drafts3 = torch.full((B_h, 5), 15, dtype=torch.int32, device=device)
            torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
                hx, TP4, vals3, ids3, qspans, drafts3, req_cnt, ctr, acc, tok
            )
            torch.cuda.synchronize(device)
            assert acc.cpu().tolist() == [4] * B_h
            assert tok.cpu().tolist() == [15] * B_h

            # 4. Strict globally empty grammar on TP4 -> EVERY rank emits (-inf, -1)!
            gm_empty = torch.zeros(
                (T_head, LOCAL_WORDS_TP4), dtype=torch.int32, device=device
            )
            ga_all = torch.ones((T_head,), dtype=torch.uint8, device=device)
            vals4, ids4 = ops.rmsnorm_lm_head_local_argmax(
                x_ones,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                grammar_bitmask=gm_empty,
                grammar_active=ga_all,
            )
            assert torch.all(torch.isneginf(vals4)), (
                f"rank={rank} T={T_head} non-strict empty!"
            )
            assert torch.all(ids4 == -1), (
                f"rank={rank} T={T_head} non-strict empty ids!"
            )

            # 5. Mixed-rank empty local grammar (only rank 2 allows 2*W+8).
            gm_r2 = torch.zeros(
                (T_head, LOCAL_WORDS_TP4), dtype=torch.int32, device=device
            )
            if rank == 2:
                gm_r2[:, 0] = 1 << 8
            vals5, ids5 = ops.rmsnorm_lm_head_local_argmax(
                x_ones,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                grammar_bitmask=gm_r2,
                grammar_active=ga_all,
            )
            if rank == 2:
                assert torch.all(ids5 == 2 * W_TP4 + 8)
            else:
                assert torch.all(torch.isneginf(vals5)) and torch.all(ids5 == -1)
            drafts5 = torch.full(
                (B_h, 5), 2 * W_TP4 + 8, dtype=torch.int32, device=device
            )
            torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
                hx, TP4, vals5, ids5, qspans, drafts5, req_cnt, ctr, acc, tok
            )
            torch.cuda.synchronize(device)
            assert acc.cpu().tolist() == [4] * B_h
            assert tok.cpu().tolist() == [2 * W_TP4 + 8] * B_h

        # 6. TP4 CG replay on padded T=64 (live=10, pad=54), toggling forced/unforced.
        T_cg = 64
        T_live_cg = 10
        B_cg = 2
        x_cg = torch.ones((T_cg, HIDDEN), dtype=torch.bfloat16, device=device)
        gm_cg = torch.full(
            (T_cg, LOCAL_WORDS_TP4), -1, dtype=torch.int32, device=device
        )
        ga_cg = torch.zeros((T_cg,), dtype=torch.uint8, device=device)
        ft_cg = torch.full((T_cg,), -1, dtype=torch.int32, device=device)
        au_cg = torch.zeros((1,), dtype=torch.int32, device=device)
        gban_cg = _make_global_ban_mask([15], VOCAB, device)
        vals_cg = torch.empty((T_cg,), dtype=torch.float32, device=device)
        ids_cg = torch.empty((T_cg,), dtype=torch.int32, device=device)
        qspans_cg = torch.tensor(
            [[0, 5, 0], [5, 5, 0]], dtype=torch.int32, device=device
        )
        req_cnt_cg = torch.tensor([B_cg], dtype=torch.int32, device=device)
        drafts_cg = torch.zeros((B_cg, 5), dtype=torch.int32, device=device)
        ctr_cg = torch.zeros((B_cg,), dtype=torch.int64, device=device)
        acc_cg = torch.empty((B_cg,), dtype=torch.int32, device=device)
        tok_cg = torch.empty((B_cg,), dtype=torch.int32, device=device)

        def _cg_step() -> None:
            ops.rmsnorm_lm_head_local_argmax(
                x_cg,
                norm_w,
                0.0,
                w_local,
                vocab_begin=v_beg,
                out_vals=vals_cg,
                out_ids=ids_cg,
                banned_bitmask=gban_cg,
                grammar_bitmask=gm_cg,
                grammar_active=ga_cg,
                forced_tokens=ft_cg,
                any_unforced_row_dev=au_cg,
            )
            torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
                hx,
                TP4,
                vals_cg,
                ids_cg,
                qspans_cg,
                drafts_cg,
                req_cnt_cg,
                ctr_cg,
                acc_cg,
                tok_cg,
            )

        # Warmup & capture
        ga_cg[:T_live_cg] = 1
        ft_cg[:T_live_cg] = 2 * W_TP4 + 8
        au_cg.fill_(0)
        _cg_step()
        torch.cuda.synchronize(device)
        dist.barrier()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _cg_step()
        torch.cuda.synchronize(device)
        dist.barrier()

        for step in range(20):
            if step % 2 == 0:
                # All-forced padded replay with NaN x!
                x_cg.fill_(float("nan"))
                ga_cg.zero_()
                ga_cg[:T_live_cg] = 1
                ft_cg.fill_(-1)
                ft_cg[:T_live_cg] = W_TP4 + 42
                au_cg.fill_(0)
                drafts_cg.fill_(W_TP4 + 42)
                exp_tok = W_TP4 + 42
            else:
                # Unforced replay (15 banned -> rank 3 tok 3*W+99 wins!)
                x_cg.fill_(1.0)
                ga_cg.zero_()
                ga_cg[:T_live_cg] = 1
                ft_cg.fill_(-1)
                au_cg.fill_(1)
                drafts_cg.fill_(3 * W_TP4 + 99)
                exp_tok = 3 * W_TP4 + 99
            dist.barrier()
            g.replay()
            torch.cuda.synchronize(device)
            assert acc_cg.cpu().tolist() == [4, 4], f"CG step={step} rank={rank}"
            assert tok_cg.cpu().tolist() == [exp_tok, exp_tok], (
                f"CG step={step} rank={rank}"
            )

        dist.barrier()
    finally:
        if hx >= 0:
            torch.ops.keel_deepseek_v41.hx_close(hx)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(
    not (HAS_NATIVE and torch.cuda.device_count() >= 4),
    reason="Requires 4 CUDA GPUs and SM90a native _C.so",
)
def test_tp4_strict_global_ban_padding_and_cg() -> None:
    """Verify strict empty, global ban consensus, padding fast-exit, and CG on TP4."""
    mp.spawn(_tp4_strict_worker, args=(29671,), nprocs=TP4, join=True)
