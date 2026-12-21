# SPDX-License-Identifier: Apache-2.0
"""GPU correctness, race-freedom, and strict empty-support tests for sample_filtered.cu.

Covers:
1. Strict global empty-support failure emitting sentinel ``-1`` (no relaxed
   unbanned argmax fallback) across ``sample_rows_filtered``,
   ``verify_accept_filtered``,
   ``hx_merge_row_argmax``, and ``verify_greedy_from_argmax`` on TP1 and TP4.
2. Reachability in Verify: previous valid draft rows are accepted, reached empty
   rows emit ``-1``, and unreachable empty tail rows are ignored.
3. Head empty-local ``(-inf, -1)`` merge semantics: never decodes to ``131071``;
   rank-local empty shards yield to valid peer shards; ties select smallest global id.
4. NaN / +inf / -inf handling, out-of-range draft tokens, dynamic bans, and
   dropped-mass / tie-boundary exactness (including partial-tie CTA prefix scans).
5. Medium-sparse grammar streaming stress (``64 < cta_allowed_cnt <= 12.5%``) across
   cluster sizes C=8/4/2/1 to guard against shared-memory ``cand_count`` races.
"""

from __future__ import annotations

import math
import os
import time

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.keel.models.deepseek_v41 import ops

pytestmark = pytest.mark.gpu

VOCAB = 129280
TP4 = 4
W_TP4 = VOCAB // TP4  # 32320
WORDS_TP4 = (W_TP4 + 31) // 32  # 1010
WORDS_FULL = (VOCAB + 31) // 32  # 4040

HAS_CUDA = torch.cuda.is_available()
HAS_NATIVE = (
    HAS_CUDA
    and ops.has_native_op("sample_decode_filtered_step")
    and ops.has_native_op("verify_accept_filtered_step")
    and ops.has_native_op("hx_merge_row_argmax")
    and ops.has_native_op("verify_greedy_from_argmax")
)
HAS_4_GPUS = HAS_NATIVE and torch.cuda.device_count() >= 4


def _wait_gpu_ready(device: torch.device) -> None:
    _ = torch.empty((1,), device=device)
    torch.cuda.synchronize(device)


def _pack_bitmask_from_indices(
    rows: int, width: int, allowed_lists: list[list[int]], device: torch.device
) -> torch.Tensor:
    words = (width + 31) // 32
    buf = torch.zeros((rows, words), dtype=torch.int64)
    for r, idxs in enumerate(allowed_lists):
        for idx in idxs:
            if 0 <= idx < width:
                buf[r, idx >> 5] |= 1 << (idx & 31)
    signed = torch.where(buf >= (1 << 31), buf - (1 << 32), buf).to(torch.int32)
    return signed.to(device=device).contiguous()


def _ref_filtered_probs_strict(
    logits_row: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    min_p: float,
) -> torch.Tensor | None:
    """Strict FP64 reference matching kernel semantics; returns None if empty."""
    x = logits_row.detach().cpu().float()
    finite = torch.isfinite(x)
    if not finite.any():
        return None
    if temperature <= 0.0 or top_k == 1:
        masked = torch.where(finite, x, torch.full_like(x, float("-inf")))
        tok = int(masked.argmax().item())
        out = torch.zeros_like(x, dtype=torch.float64)
        out[tok] = 1.0
        return out

    temp = max(float(temperature), 1e-5)
    scaled = torch.where(finite, x / temp, torch.full_like(x, float("-inf")))
    finite_s = torch.isfinite(scaled)
    if not finite_s.any():
        return None
    scaled = torch.where(finite_s, scaled, torch.full_like(scaled, float("-inf")))

    n_fin = int(finite_s.sum().item())
    if 0 < top_k < n_fin:
        top_vals, _ = torch.topk(scaled, int(top_k))
        cutoff = top_vals[-1]
        scaled = torch.where(
            scaled < cutoff, torch.full_like(scaled, float("-inf")), scaled
        )

    s_max = float(scaled.max().item())
    w = torch.where(
        torch.isfinite(scaled),
        torch.exp(scaled.double() - s_max),
        torch.zeros_like(scaled, dtype=torch.float64),
    )
    if 0.0 < min_p < 1.0:
        w = torch.where(w >= float(min_p), w, torch.zeros_like(w))
    z = float(w.sum().item())
    if not math.isfinite(z) or z <= 0.0:
        return None
    probs = w / z
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True, stable=True)
        cum = torch.cumsum(sorted_p, dim=-1)
        remove = (cum - sorted_p) > float(top_p)
        remove[0] = False
        kept_p = torch.where(remove, torch.zeros_like(sorted_p), sorted_p)
        probs = torch.zeros_like(probs)
        probs.scatter_(0, sorted_idx, kept_p)
        z2 = float(probs.sum().item())
        if not math.isfinite(z2) or z2 <= 0.0:
            return None
        probs = probs / z2
    return probs


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
def test_strict_empty_support_sample_rows_tp1() -> None:
    """All empty-support paths in sample_rows_filtered must emit -1 (never fallback)."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    W = W_TP4
    B = 10
    gen = torch.Generator(device=device).manual_seed(20261216)
    logits = (
        torch.randn((B, W), dtype=torch.float32, device=device, generator=gen) * 2.0
    )

    # Row 0: greedy + all-zero grammar bitmask -> -1
    # Row 1: unfiltered stoch + all-zero grammar bitmask -> -1
    # Row 2: fast top_k=32 + all-zero grammar bitmask -> -1
    # Row 3: fast top_p=0.9 + grammar allows only token 17, which is dynamically banned
    # -> -1
    # Row 4: fast min_p=0.05 + forced_token=29 dynamically banned & empty bitmask -> -1
    # Row 5: exact fallback top_k=256 + all-zero grammar bitmask -> -1
    # Row 6: greedy + all -inf logits (unconstrained) -> -1
    # Row 7: greedy + all NaN & +inf logits (unconstrained) -> -1
    # Row 8: greedy + stray NaN and +inf alongside finite token 1234 -> must pick 1234
    # Row 9: fast top_p=0.9 + stray NaN/+inf alongside finite tokens [50, 51] -> must
    # pick 50 or 51
    logits[6].fill_(float("-inf"))
    logits[7, : W // 2] = float("nan")
    logits[7, W // 2 :] = float("inf")
    logits[8].fill_(-10.0)
    logits[8, 0] = float("nan")
    logits[8, 1] = float("inf")
    logits[8, 1234] = 9.5
    logits[9].fill_(float("-inf"))
    logits[9, 5] = float("nan")
    logits[9, 6] = float("inf")
    logits[9, 50] = 3.0
    logits[9, 51] = 2.8

    allowed = [
        [],  # row 0
        [],  # row 1
        [],  # row 2
        [17],  # row 3 (banned dynamically)
        [],  # row 4 (forced 29 banned dynamically)
        [],  # row 5
        list(range(W)),  # row 6 (inactive)
        list(range(W)),  # row 7 (inactive)
        list(range(W)),  # row 8 (inactive)
        list(range(W)),  # row 9 (inactive)
    ]
    gm = _pack_bitmask_from_indices(B, W, allowed, device)
    ga = torch.tensor([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.uint8, device=device)
    ft = torch.full((B,), -1, dtype=torch.int32, device=device)
    ft[4] = 29
    dban = torch.full((B, 4), -1, dtype=torch.int32, device=device)
    dban[3, 0] = 17
    dban[4, 0] = 29

    temps = torch.tensor(
        [0.0, 0.8, 0.7, 0.9, 0.8, 0.7, 0.0, 0.0, 0.0, 0.9],
        dtype=torch.float32,
        device=device,
    )
    top_k = torch.tensor(
        [0, 0, 32, 0, 0, 256, 0, 0, 0, 0], dtype=torch.int32, device=device
    )
    top_p = torch.tensor(
        [1.0, 1.0, 0.95, 0.9, 1.0, 0.95, 1.0, 1.0, 1.0, 0.9],
        dtype=torch.float32,
        device=device,
    )
    min_p = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    seeds = torch.arange(1000, 1000 + B, dtype=torch.int64, device=device)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=device)
    tokens_out = torch.full((B,), 99999, dtype=torch.int32, device=device)

    ops.sample_rows_filtered(
        hx_handle=-1,
        tp=1,
        logits=logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        rng_seed=seeds,
        rng_counter=ctrs,
        tokens_out=tokens_out,
        grammar_bitmask=gm,
        bitmask_is_sharded=True,
        bitmask_per_row=True,
        grammar_active=ga,
        forced_tokens=ft,
        dynamic_banned_tokens=dban,
    )
    torch.cuda.synchronize(device)
    got = tokens_out.cpu().tolist()
    for r in range(8):
        assert got[r] == -1, f"row {r} expected strict sentinel -1, got {got[r]}"
    assert got[8] == 1234, f"row 8 expected 1234 (ignoring NaN/+inf), got {got[8]}"
    assert got[9] in (50, 51), (
        f"row 9 expected 50 or 51 (ignoring NaN/+inf), got {got[9]}"
    )

    # Also test with filtered_probs_out != None (exercises greedy+probs and exact search
    # paths)
    probs_out = torch.full((B, W), -99.0, dtype=torch.float32, device=device)
    tokens_out_p = torch.full((B,), 99999, dtype=torch.int32, device=device)
    ops.sample_rows_filtered(
        hx_handle=-1,
        tp=1,
        logits=logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        rng_seed=seeds,
        rng_counter=ctrs,
        tokens_out=tokens_out_p,
        filtered_probs_out=probs_out,
        grammar_bitmask=gm,
        bitmask_is_sharded=True,
        bitmask_per_row=True,
        grammar_active=ga,
        forced_tokens=ft,
        dynamic_banned_tokens=dban,
    )
    torch.cuda.synchronize(device)
    got_p = tokens_out_p.cpu().tolist()
    for r in range(8):
        assert got_p[r] == -1, f"probs path row {r} expected -1, got {got_p[r]}"
        assert float(probs_out[r].abs().sum().item()) == 0.0
    assert got_p[8] == 1234
    assert got_p[9] in (50, 51)


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
def test_verify_reachability_and_sentinel_tp1() -> None:
    """Verify accepts previous valid rows, returns -1 only on reached empty row,
    and ignores unreachable empty tail rows across greedy, argmax, and filtered
    verify."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    W = W_TP4
    # 6 requests, each with query_span length 4 (m=3 drafts + 1 bonus) -> 24 rows
    B = 6
    Q = 4
    T = B * Q
    logits = torch.full((T, W), -20.0, dtype=torch.float32, device=device)
    query_spans = torch.tensor(
        [[b * Q, Q, 10] for b in range(B)], dtype=torch.int32, device=device
    )
    drafts = torch.zeros((B, 5), dtype=torch.int32, device=device)
    allowed: list[list[int]] = [list(range(W)) for _ in range(T)]
    ga = torch.zeros((T,), dtype=torch.uint8, device=device)

    # Req 0 (greedy): j=0 matches (100), j=1 matches (101), j=2 globally empty (and
    # draft[2]=-1!), j=3 valid
    # -> MUST accept 2, emit -1 (never match draft -1!)
    logits[0, 100] = 10.0
    logits[1, 101] = 10.0
    logits[2, 102] = 10.0
    logits[3, 103] = 10.0
    drafts[0, :3] = torch.tensor([100, 101, -1], dtype=torch.int32)
    allowed[2] = []
    ga[2] = 1

    # Req 1 (greedy): j=0 mismatches (target=200, draft=999), j=1..3 globally empty!
    # -> MUST accept 0, emit 200 (ignore unreachable empty tail!)
    logits[4, 200] = 10.0
    drafts[1, :3] = torch.tensor([999, 201, 202], dtype=torch.int32)
    for r in (5, 6, 7):
        allowed[r] = []
        ga[r] = 1

    # Req 2 (greedy): j=0..2 all match, bonus row j=3 globally empty
    # -> MUST accept 3, emit -1
    for j in range(3):
        logits[8 + j, 300 + j] = 10.0
        drafts[2, j] = 300 + j
    allowed[11] = []
    ga[11] = 1

    # Req 3 (filtered fast top_k=16): j=0,1 peaked at draft (accepted), j=2 globally
    # empty, j=3 valid
    # -> MUST accept 2, emit -1
    logits[12, 400] = 30.0
    logits[13, 401] = 30.0
    logits[15, 403] = 30.0
    drafts[3, :3] = torch.tensor([400, 401, -1], dtype=torch.int32)
    allowed[14] = []
    ga[14] = 1

    # Req 4 (filtered fast top_k=16): j=0 rejected (draft 999 has prob 0, target peaked
    # at 500),
    # j=1..3 globally empty -> MUST accept 0, emit 500 (ignore unreachable empty tail!)
    logits[16, 500] = 30.0
    drafts[4, :3] = torch.tensor([999, 501, 502], dtype=torch.int32)
    for r in (17, 18, 19):
        allowed[r] = []
        ga[r] = 1

    # Req 5 (unfiltered stoch): j=0..2 accepted, bonus row j=3 globally empty -> accept
    # 3, emit -1
    for j in range(3):
        logits[20 + j, 600 + j] = 30.0
        drafts[5, j] = 600 + j
    allowed[23] = []
    ga[23] = 1

    gm = _pack_bitmask_from_indices(T, W, allowed, device)
    temps = torch.tensor(
        [0.0, 0.0, 0.0, 0.7, 0.7, 0.7], dtype=torch.float32, device=device
    )
    top_k = torch.tensor([0, 0, 0, 16, 16, 0], dtype=torch.int32, device=device)
    seeds = torch.arange(200, 200 + B, dtype=torch.int64, device=device)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=device)
    acc_out = torch.full((B,), -99, dtype=torch.int32, device=device)
    tok_out = torch.full((B,), -99, dtype=torch.int32, device=device)
    trig_guard = torch.full((B,), -1, dtype=torch.int32, device=device)
    trig_fired = torch.full((B,), 99, dtype=torch.uint8, device=device)

    ops.verify_accept_filtered(
        hx_handle=-1,
        tp=1,
        target_logits=logits,
        query_spans=query_spans,
        draft_tokens=drafts,
        temperatures=temps,
        top_k=top_k,
        rng_seed=seeds,
        rng_counter=ctrs,
        accepted_counts_out=acc_out,
        next_tokens_out=tok_out,
        grammar_bitmask=gm,
        bitmask_is_sharded=True,
        bitmask_per_row=True,
        grammar_active=ga,
        trigger_guard_tokens=trig_guard,
        trigger_fired_out=trig_fired,
    )
    torch.cuda.synchronize(device)

    assert acc_out.cpu().tolist() == [2, 0, 3, 2, 0, 3]
    assert tok_out.cpu().tolist() == [-1, 200, -1, -1, 500, -1]
    assert trig_fired.cpu().tolist() == [0, 0, 0, 0, 0, 0]

    # Also test verify_greedy_from_argmax and hx_merge_row_argmax on TP1 with (-inf, -1)
    local_vals = torch.tensor(
        [
            10.0,
            10.0,
            float("-inf"),
            10.0,  # req 0: empty at j=2
            10.0,
            float("-inf"),
            float("-inf"),
            float("-inf"),  # req 1: mismatch at j=0, empty tail
            10.0,
            10.0,
            10.0,
            float("nan"),  # req 2: NaN bonus -> -1
        ],
        dtype=torch.float32,
        device=device,
    )
    local_ids = torch.tensor(
        [
            100,
            101,
            -1,
            103,
            200,
            -1,
            -1,
            -1,
            300,
            301,
            302,
            5,
        ],
        dtype=torch.int32,
        device=device,
    )
    merged = torch.full((12,), 99999, dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.hx_merge_row_argmax(-1, 1, local_vals, local_ids, None, merged)
    torch.cuda.synchronize(device)
    assert merged.cpu().tolist() == [
        100,
        101,
        -1,
        103,
        200,
        -1,
        -1,
        -1,
        300,
        301,
        302,
        -1,
    ]

    acc_a = torch.full((3,), -99, dtype=torch.int32, device=device)
    tok_a = torch.full((3,), -99, dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
        -1,
        1,
        local_vals,
        local_ids,
        query_spans[:3].contiguous(),
        drafts[:3].contiguous(),
        None,
        None,
        acc_a,
        tok_a,
    )
    torch.cuda.synchronize(device)
    assert acc_a.cpu().tolist() == [2, 0, 3]
    assert tok_a.cpu().tolist() == [-1, 200, -1]


@pytest.mark.slow
@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
@pytest.mark.parametrize("batch_size", [4, 24, 64, 112])
def test_medium_sparse_stress_and_determinism(batch_size: int) -> None:
    """Stress the medium-sparse streaming scan (64 < cta_allowed_cnt <= 12.5%) across
    all cluster sizes C=8 (B<=16), C=4 (B<=48), C=2 (B<=96), C=1 (B>96) for
    race-freedom and bit-exact determinism against strict FP64 reference."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    W = W_TP4
    gen = torch.Generator(device=device).manual_seed(9000 + batch_size)
    logits = (
        torch.randn((batch_size, W), dtype=torch.float32, device=device, generator=gen)
        * 1.8
    )

    # Construct per-row allowed bitmasks with varied popcounts hitting sparse,
    # medium-sparse (65..1800 per CTA), and boundary compaction counts (128, 129, 256,
    # 512, 513).
    pop_schedule = [65, 80, 128, 129, 200, 257, 380, 512, 513, 700, 1024, 1600]
    allowed_lists: list[list[int]] = []
    # Cluster count mirrors dispatch_sample_filtered_tp
    c_size = (
        8
        if batch_size <= 16
        else (4 if batch_size <= 48 else (2 if batch_size <= 96 else 1))
    )
    cta_w = W // c_size
    for r in range(batch_size):
        target_cta_pop = pop_schedule[r % len(pop_schedule)]
        # Cap at 10% of cta_w so medium-sparse branch (<= 12.5%) is definitely entered.
        target_cta_pop = min(target_cta_pop, max(65, (cta_w // 10) - 2))
        idxs: list[int] = []
        # Populate CTA 0 densely near start and across chunks to stress chunk compaction
        # & overflow!
        step = max(1, cta_w // target_cta_pop)
        for c in range(c_size):
            base = c * cta_w
            if r % 3 == 0:
                # Clustered at start of CTA slice + strided tail -> triggers early
                # seeding + Pass 1b compaction
                burst = min(target_cta_pop, 400)
                for k in range(burst):
                    idxs.append(base + k * 2)
                rem = target_cta_pop - burst
                for k in range(rem):
                    idxs.append(base + 1000 + k * max(1, (cta_w - 1000) // max(1, rem)))
            else:
                for k in range(target_cta_pop):
                    col = base + (k * step) % cta_w
                    idxs.append(col)
        allowed_lists.append(sorted(set(idxs)))

    gm = _pack_bitmask_from_indices(batch_size, W, allowed_lists, device)
    ga = torch.ones((batch_size,), dtype=torch.uint8, device=device)

    temps = torch.full((batch_size,), 0.85, dtype=torch.float32, device=device)
    top_k = torch.tensor(
        [
            0 if (r % 3 == 0) else (64 if (r % 3 == 1) else 128)
            for r in range(batch_size)
        ],
        dtype=torch.int32,
        device=device,
    )
    top_p = torch.tensor(
        [0.92 if (r % 2 == 0) else 1.0 for r in range(batch_size)],
        dtype=torch.float32,
        device=device,
    )
    min_p = torch.tensor(
        [0.05 if (r % 4 == 1) else 0.0 for r in range(batch_size)],
        dtype=torch.float32,
        device=device,
    )
    seeds = torch.arange(3000, 3000 + batch_size, dtype=torch.int64, device=device)
    ctrs = torch.zeros((batch_size,), dtype=torch.int64, device=device)

    # Run 25 repeats and verify 100% bit-exact determinism + support membership!
    first_out: list[int] | None = None
    out = torch.empty((batch_size,), dtype=torch.int32, device=device)
    for rep in range(25):
        ops.sample_rows_filtered(
            hx_handle=-1,
            tp=1,
            logits=logits,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            rng_seed=seeds,
            rng_counter=ctrs,
            tokens_out=out,
            grammar_bitmask=gm,
            bitmask_is_sharded=True,
            bitmask_per_row=True,
            grammar_active=ga,
        )
        torch.cuda.synchronize(device)
        cur = out.cpu().tolist()
        if first_out is None:
            first_out = cur
        else:
            assert cur == first_out, (
                f"Non-deterministic output on rep={rep} B={batch_size}!"
            )

    assert first_out is not None
    # Verify against filtered_probs_out path (exact find_filtered_support) bit-for-bit!
    out_exact = torch.empty((batch_size,), dtype=torch.int32, device=device)
    probs_exact = torch.empty((batch_size, W), dtype=torch.float32, device=device)
    ops.sample_rows_filtered(
        hx_handle=-1,
        tp=1,
        logits=logits,
        temperatures=temps,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        rng_seed=seeds,
        rng_counter=ctrs,
        tokens_out=out_exact,
        filtered_probs_out=probs_exact,
        grammar_bitmask=gm,
        bitmask_is_sharded=True,
        bitmask_per_row=True,
        grammar_active=ga,
    )
    torch.cuda.synchronize(device)
    exact_list = out_exact.cpu().tolist()
    for r in range(batch_size):
        assert first_out[r] == exact_list[r], (
            f"Fast vs exact mismatch B={batch_size} row={r}: "
            f"fast={first_out[r]} exact={exact_list[r]}"
        )
        assert float(probs_exact[r, first_out[r]].item()) > 0.0


@pytest.mark.skipif(not HAS_NATIVE, reason="Requires SM90a native _C.so on CUDA")
def test_partial_tie_and_lse_overflow_tp1() -> None:
    """Verify partial-tie CTA prefix scans (no tie_warp_totals WAR race) and
    base-2 LSE overflow fallback (x = 2.5e38f where x*log2(e) overflows)."""
    device = torch.device("cuda:0")
    _wait_gpu_ready(device)

    W = W_TP4
    B = 4
    logits = torch.full((B, W), -50.0, dtype=torch.float32, device=device)
    # Row 0: ALL W tokens tied at 1.0, top_p=0.37 -> forces partial_tie_cta across C=8
    # CTAs!
    logits[0].fill_(1.0)
    # Row 1: 1000 tokens tied at 2.0 across multiple CTAs, top_p=0.5003 -> partial tie!
    logits[1, :1000] = 2.0
    # Row 2: huge finite logits 2.5e38f where x * log2(e) overflows to +inf while x /
    # 1.0 is finite!
    logits[2].fill_(float("-inf"))
    logits[2, 10] = 2.5e38
    logits[2, 20] = 2.5e38
    logits[2, 30] = 2.5e38
    # Row 3: dropped mass stress: 128 tokens at 5.0 in seed + 400 tokens at 4.95 later,
    # top_p=0.95
    for k in range(128):
        logits[3, 4 * k] = 5.0
    logits[3, 2000:2400] = 4.95

    temps = torch.ones((B,), dtype=torch.float32, device=device)
    top_p = torch.tensor([0.37, 0.5003, 0.9, 0.95], dtype=torch.float32, device=device)
    seeds = torch.arange(500, 500 + B, dtype=torch.int64, device=device)
    ctrs = torch.zeros((B,), dtype=torch.int64, device=device)

    out_fast = torch.empty((B,), dtype=torch.int32, device=device)
    out_exact = torch.empty((B,), dtype=torch.int32, device=device)
    probs_out = torch.empty((B, W), dtype=torch.float32, device=device)

    for _ in range(15):
        ops.sample_rows_filtered(
            hx_handle=-1,
            tp=1,
            logits=logits,
            temperatures=temps,
            top_p=top_p,
            rng_seed=seeds,
            rng_counter=ctrs,
            tokens_out=out_fast,
        )
        ops.sample_rows_filtered(
            hx_handle=-1,
            tp=1,
            logits=logits,
            temperatures=temps,
            top_p=top_p,
            rng_seed=seeds,
            rng_counter=ctrs,
            tokens_out=out_exact,
            filtered_probs_out=probs_out,
        )
        torch.cuda.synchronize(device)
        assert out_fast.cpu().tolist() == out_exact.cpu().tolist()

    # Verify tie cutoff counts match exact FP64 reference!
    for r in (0, 1, 2, 3):
        ref = _ref_filtered_probs_strict(logits[r], 1.0, 0, float(top_p[r].item()), 0.0)
        assert ref is not None
        got_p = probs_out[r].cpu().double()
        assert float((got_p - ref).abs().sum().item()) < 1e-4, f"row {r} L1 mismatch"
        tok = int(out_fast[r].item())
        assert float(ref[tok].item()) > 0.0, f"row {r} picked zero-prob token {tok}"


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
        hx = torch.ops.keel_deepseek_v41.hx_create(rank, TP4, 256, True)
        blob = torch.ops.keel_deepseek_v41.hx_export_blob(hx).cpu()
        all_blobs = [torch.empty_like(blob) for _ in range(TP4)]
        dist.all_gather(all_blobs, blob)
        torch.ops.keel_deepseek_v41.hx_import_blobs(hx, torch.cat(all_blobs, dim=0))
        dist.barrier()
        torch.ops.keel_deepseek_v41.hx_prepare(hx)
        dist.barrier()

        vocab_begin = rank * W_TP4

        # ---- Test 1: hx_merge_row_argmax & verify_greedy_from_argmax with (-inf, -1)
        # ----
        # 6 rows:
        #   r0: all ranks (-inf, -1) -> MUST be -1 (never 131071!)
        #   r1: only rank 2 has (-5.0, 2*W + 55), others (-inf, -1) -> 2*W + 55
        #   r2: tie between rank 1 (3.5, 1*W + 10) and rank 3 (3.5, 3*W + 2) -> smaller
        # global id 1*W + 10
        #   r3: rank 0 has (NaN, 7), rank 3 has (-100.0, 3*W + 99), others (-inf, -1) ->
        # 3*W + 99
        #   r4: all ranks (NaN/+inf/-inf) -> -1
        #   r5: only rank 0 has (0.0, 0), others (-inf, -1) -> 0
        vals = torch.full((6,), float("-inf"), dtype=torch.float32, device=device)
        ids = torch.full((6,), -1, dtype=torch.int32, device=device)
        if rank == 2:
            vals[1] = -5.0
            ids[1] = 2 * W_TP4 + 55
        if rank == 1:
            vals[2] = 3.5
            ids[2] = 1 * W_TP4 + 10
        if rank == 3:
            vals[2] = 3.5
            ids[2] = 3 * W_TP4 + 2
            vals[3] = -100.0
            ids[3] = 3 * W_TP4 + 99
        if rank == 0:
            vals[3] = float("nan")
            ids[3] = 7
            vals[4] = float("nan")
            ids[4] = 8
            vals[5] = 0.0
            ids[5] = 0
        elif rank == 1:
            vals[4] = float("inf")
            ids[4] = W_TP4 + 1

        merged = torch.full((6,), 99999, dtype=torch.int32, device=device)
        torch.ops.keel_deepseek_v41.hx_merge_row_argmax(hx, TP4, vals, ids, None, merged)
        torch.cuda.synchronize(device)
        assert merged.cpu().tolist() == [
            -1,
            2 * W_TP4 + 55,
            1 * W_TP4 + 10,
            3 * W_TP4 + 99,
            -1,
            0,
        ], f"rank {rank} hx_merge_row_argmax got {merged.cpu().tolist()}"

        # verify_greedy_from_argmax reachability on TP4:
        # Req 0: rows [1, 2, 0, 5] (drafts match r1, r2, then r0 is empty with draft=-1)
        # -> acc=2, tok=-1
        # Req 1: rows [5, 0, 4] (draft[0]=999 mismatches r5=0, tail r0/r4 empty) ->
        # acc=0, tok=0
        v_vals = torch.stack(
            [vals[1], vals[2], vals[0], vals[5], vals[5], vals[0], vals[4]]
        ).contiguous()
        v_ids = torch.stack(
            [ids[1], ids[2], ids[0], ids[5], ids[5], ids[0], ids[4]]
        ).contiguous()
        spans = torch.tensor([[0, 4, 5], [4, 3, 5]], dtype=torch.int32, device=device)
        vdrafts = torch.tensor(
            [[2 * W_TP4 + 55, 1 * W_TP4 + 10, -1, 0, 0], [999, -1, -1, 0, 0]],
            dtype=torch.int32,
            device=device,
        )
        v_acc = torch.full((2,), -99, dtype=torch.int32, device=device)
        v_tok = torch.full((2,), -99, dtype=torch.int32, device=device)
        torch.ops.keel_deepseek_v41.verify_greedy_from_argmax(
            hx, TP4, v_vals, v_ids, spans, vdrafts, None, None, v_acc, v_tok
        )
        torch.cuda.synchronize(device)
        assert v_acc.cpu().tolist() == [2, 0], f"rank {rank} acc={v_acc.cpu().tolist()}"
        assert v_tok.cpu().tolist() == [-1, 0], (
            f"rank {rank} tok={v_tok.cpu().tolist()}"
        )

        # ---- Test 2: sample_rows_filtered TP4 strict empty, rank-local empty, medium-
        # sparse, ties ----
        B = 8
        torch.manual_seed(4242)
        full_logits = torch.randn((B, VOCAB), dtype=torch.float32) * 2.0
        # Row 0: global empty grammar (greedy) -> -1
        # Row 1: global empty grammar (fast top_k=32) -> -1
        # Row 2: global empty grammar (fast top_p=0.9) -> -1
        # Row 3: rank-local empty on ranks 0,1,3; only rank 2 allows 80 tokens (medium-
        # sparse!) -> in rank 2's set
        # Row 4: forced disagreement (rank 0 forced=5, others -1) + empty grammar -> -1
        # (no deadlock!)
        # Row 5: global tie across all 4 ranks (all 1.5, top_p=0.4) -> deterministic
        # consensus across all 4 ranks
        # Row 6: rank 0 all NaN, rank 1..3 finite -> valid token from rank 1..3
        # Row 7: all ranks all -inf -> -1
        full_logits[5].fill_(1.5)
        full_logits[6, :W_TP4] = float("nan")
        full_logits[7].fill_(float("-inf"))

        local_logits = (
            full_logits[:, vocab_begin : vocab_begin + W_TP4].contiguous().to(device)
        )
        allowed: list[list[int]] = []
        for r in range(B):
            if r in (0, 1, 2, 4):
                allowed.append([])
            elif r == 3:
                allowed.append(list(range(10, 90)) if rank == 2 else [])
            else:
                allowed.append(list(range(W_TP4)))
        gm = _pack_bitmask_from_indices(B, W_TP4, allowed, device)
        ga = torch.tensor([1, 1, 1, 1, 1, 0, 0, 0], dtype=torch.uint8, device=device)
        ft = torch.full((B,), -1, dtype=torch.int32, device=device)
        if rank == 0:
            ft[4] = 5  # deliberate cross-rank forced disagreement on empty grammar row!

        temps = torch.tensor(
            [0.0, 0.8, 0.9, 0.8, 0.7, 1.0, 0.0, 0.8], dtype=torch.float32, device=device
        )
        top_k = torch.tensor(
            [0, 32, 0, 32, 32, 0, 0, 32], dtype=torch.int32, device=device
        )
        top_p = torch.tensor(
            [1.0, 0.95, 0.9, 0.95, 0.95, 0.4, 1.0, 0.95],
            dtype=torch.float32,
            device=device,
        )
        seeds = torch.arange(800, 800 + B, dtype=torch.int64, device=device)
        ctrs = torch.zeros((B,), dtype=torch.int64, device=device)
        out = torch.full((B,), 99999, dtype=torch.int32, device=device)

        ops.sample_rows_filtered(
            hx_handle=hx,
            tp=TP4,
            logits=local_logits,
            temperatures=temps,
            top_k=top_k,
            top_p=top_p,
            rng_seed=seeds,
            rng_counter=ctrs,
            tokens_out=out,
            grammar_bitmask=gm,
            bitmask_is_sharded=True,
            bitmask_per_row=True,
            grammar_active=ga,
            forced_tokens=ft,
        )
        torch.cuda.synchronize(device)
        got = out.cpu().tolist()

        # Verify all 4 ranks produced IDENTICAL output!
        gathered = [torch.empty((B,), dtype=torch.int32) for _ in range(TP4)]
        dist.all_gather(gathered, out.cpu())
        for q in range(TP4):
            assert gathered[q].tolist() == got, (
                f"TP4 mismatch: rank {q} {gathered[q].tolist()} vs {got}"
            )

        assert got[0] == -1
        assert got[1] == -1
        assert got[2] == -1
        assert 2 * W_TP4 + 10 <= got[3] < 2 * W_TP4 + 90
        assert got[4] == -1
        assert 0 <= got[5] < int(0.4 * VOCAB) + 2
        assert got[6] >= W_TP4  # rank 0 was all NaN
        assert got[7] == -1

        # ---- Test 3: verify_accept_filtered TP4 reachability & rank-local empty ----
        # 3 requests x 4 rows = 12 rows
        T = 12
        full_v = torch.full((T, VOCAB), -20.0, dtype=torch.float32)
        v_spans = torch.tensor(
            [[0, 4, 10], [4, 4, 10], [8, 4, 10]], dtype=torch.int32, device=device
        )
        v_drafts = torch.zeros((3, 5), dtype=torch.int32, device=device)
        v_allowed: list[list[int]] = [list(range(W_TP4)) for _ in range(T)]
        v_ga = torch.zeros((T,), dtype=torch.uint8, device=device)

        # Req 0 (filtered top_k=32): j=0 accepted (rank 3 token), j=1 globally empty ->
        # acc=1, tok=-1
        t0 = 3 * W_TP4 + 42
        full_v[0, t0] = 30.0
        v_drafts[0, 0] = t0
        v_drafts[0, 1] = -1
        v_allowed[1] = []
        v_ga[1] = 1

        # Req 1 (filtered top_k=32): j=0 rejected (rank-local empty on 0,1,2; only rank
        # 3 allows [100..104]),
        # tail j=1..3 globally empty -> acc=0, tok in rank 3's [100..104] (unreachable
        # empty tail ignored!)
        for k in range(100, 105):
            full_v[4, 3 * W_TP4 + k] = 15.0 + 0.1 * (k - 100)
        v_drafts[1, 0] = 123  # not allowed -> prob 0 -> rejected
        v_allowed[4] = list(range(100, 105)) if rank == 3 else []
        v_ga[4] = 1
        for r in (5, 6, 7):
            v_allowed[r] = []
            v_ga[r] = 1

        # Req 2 (greedy): j=0..2 all match across different ranks, bonus row j=3
        # globally empty -> acc=3, tok=-1
        for j in range(3):
            tok_j = (j + 1) * W_TP4 + 77 + j
            full_v[8 + j, tok_j] = 25.0
            v_drafts[2, j] = tok_j
        v_allowed[11] = []
        v_ga[11] = 1

        local_v = full_v[:, vocab_begin : vocab_begin + W_TP4].contiguous().to(device)
        v_gm = _pack_bitmask_from_indices(T, W_TP4, v_allowed, device)
        v_temps = torch.tensor([0.8, 0.8, 0.0], dtype=torch.float32, device=device)
        v_tk = torch.tensor([32, 32, 0], dtype=torch.int32, device=device)
        v_seeds = torch.tensor([901, 902, 903], dtype=torch.int64, device=device)
        v_ctrs = torch.zeros((3,), dtype=torch.int64, device=device)
        acc_o = torch.full((3,), -99, dtype=torch.int32, device=device)
        tok_o = torch.full((3,), -99, dtype=torch.int32, device=device)

        ops.verify_accept_filtered(
            hx_handle=hx,
            tp=TP4,
            target_logits=local_v,
            query_spans=v_spans,
            draft_tokens=v_drafts,
            temperatures=v_temps,
            top_k=v_tk,
            rng_seed=v_seeds,
            rng_counter=v_ctrs,
            accepted_counts_out=acc_o,
            next_tokens_out=tok_o,
            grammar_bitmask=v_gm,
            bitmask_is_sharded=True,
            bitmask_per_row=True,
            grammar_active=v_ga,
        )
        torch.cuda.synchronize(device)
        assert acc_o.cpu().tolist() == [1, 0, 3], (
            f"rank {rank} acc_o={acc_o.cpu().tolist()}"
        )
        got_v = tok_o.cpu().tolist()
        assert got_v[0] == -1
        assert 3 * W_TP4 + 100 <= got_v[1] < 3 * W_TP4 + 105
        assert got_v[2] == -1

        g_v = [torch.empty((3,), dtype=torch.int32) for _ in range(TP4)]
        dist.all_gather(g_v, tok_o.cpu())
        for q in range(TP4):
            assert g_v[q].tolist() == got_v

    finally:
        if hx >= 0:
            dist.barrier()
            torch.ops.keel_deepseek_v41.hx_close(hx)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not HAS_4_GPUS, reason="Requires 4 CUDA GPUs and native _C.so")
def test_tp4_strict_empty_rank_local_and_reachability() -> None:
    """End-to-end TP4 (GPU0..3) strict empty, argmax merge, and reachability test."""
    port = 29640 + (os.getpid() % 1000)
    mp.spawn(_tp4_strict_worker, args=(port,), nprocs=TP4, join=True)


def _reference_row_scores_fp64(logits_1d: torch.Tensor, tok: int, k: int):
    x = logits_1d.to(torch.float64)
    if torch.all(torch.isneginf(x)):
        sel = float("-inf")
        tops = [(i, float("-inf")) for i in range(k)]
        return sel, tops
    lse = torch.logsumexp(x, dim=-1)
    lps = x - lse
    sel = float(lps[tok].item()) if 0 <= tok < x.numel() else float("-inf")
    if k == 0:
        return sel, []
    # Stable descending sort preserves smaller global token ID on ties.
    order = torch.argsort(x, descending=True, stable=True)[:k]
    tops = [(int(i.item()), float(lps[i].item())) for i in order]
    return sel, tops


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops.keel_deepseek_v41, "sharded_token_logprob_topk"),
    reason="CUDA + sharded_token_logprob_topk required",
)
@pytest.mark.parametrize("top_k", [0, 1, 3, 20, 128])
def test_tp1_sharded_token_logprob_topk_and_verify_mode(top_k: int) -> None:
    """3E: TP1 fused HX top-k logprobs (explicit + Verify mode) match FP64 reference <1e-5."""
    device = torch.device("cuda:0")
    torch.manual_seed(1703 + top_k)
    rows = 10
    W = VOCAB
    logits = torch.randn((rows, W), dtype=torch.float32, device=device) * 3.0
    # Inject cross-vocab ties on row 1, monotonically increasing row 2, all -inf row 3.
    logits[1, :500] = 9.25
    logits[2] = torch.linspace(-10.0, 10.0, W, dtype=torch.float32, device=device)
    logits[3].fill_(float("-inf"))
    toks = [42, 7, W - 1, 100, 12345, 0, W - 2, 55555, 99999, 10]
    tok_t = torch.tensor(toks, dtype=torch.int32, device=device)

    lp_out = torch.full((rows,), -999.0, dtype=torch.float32, device=device)
    tlp_out = (
        torch.full((rows, top_k), -999.0, dtype=torch.float32, device=device)
        if top_k > 0
        else None
    )
    tid_out = (
        torch.full((rows, top_k), -999, dtype=torch.int32, device=device)
        if top_k > 0
        else None
    )
    torch.ops.keel_deepseek_v41.sharded_token_logprob_topk(
        -1, 1, logits, tok_t, top_k, lp_out, tlp_out, tid_out
    )
    torch.cuda.synchronize(device)

    logits_cpu = logits.cpu()
    lp_cpu = lp_out.cpu().tolist()
    tlp_cpu = tlp_out.cpu().tolist() if tlp_out is not None else None
    tid_cpu = tid_out.cpu().tolist() if tid_out is not None else None

    for r in range(rows):
        ref_sel, ref_tops = _reference_row_scores_fp64(logits_cpu[r], toks[r], top_k)
        if math.isinf(ref_sel):
            assert math.isinf(lp_cpu[r]) and lp_cpu[r] < 0
        else:
            assert abs(lp_cpu[r] - ref_sel) < 1e-5, f"row={r} got={lp_cpu[r]} ref={ref_sel}"
        if top_k > 0 and tlp_cpu is not None and tid_cpu is not None:
            for m in range(top_k):
                rid, rlp = ref_tops[m]
                assert tid_cpu[r][m] == rid, f"row={r} m={m} id={tid_cpu[r][m]} ref={rid}"
                if math.isinf(rlp):
                    assert math.isinf(tlp_cpu[r][m]) and tlp_cpu[r][m] < 0
                else:
                    assert abs(tlp_cpu[r][m] - rlp) < 1e-5

    # Verify-mode test: 2 requests of length 5; req 0 has acc=2 (emits rows 0,1,2),
    # req 1 has score_mask=0 (must be skipped untouched).
    spans = torch.tensor([[0, 5, 10], [5, 5, 20]], dtype=torch.int32, device=device)
    row_reqs = torch.tensor([0] * 5 + [1] * 5, dtype=torch.int32, device=device)
    drafts = torch.tensor([[42, 7, 111, 222, 0], [1, 2, 3, 4, 0]], dtype=torch.int32, device=device)
    acc = torch.tensor([2, 4], dtype=torch.int32, device=device)
    nxt = torch.tensor([W - 1, 99], dtype=torch.int32, device=device)
    req_cnt = torch.tensor([2], dtype=torch.int32, device=device)
    mask = torch.tensor([1, 0], dtype=torch.uint8, device=device)

    lp_v = torch.full((rows,), -777.0, dtype=torch.float32, device=device)
    tlp_v = (
        torch.full((rows, top_k), -777.0, dtype=torch.float32, device=device)
        if top_k > 0
        else None
    )
    tid_v = (
        torch.full((rows, top_k), -777, dtype=torch.int32, device=device)
        if top_k > 0
        else None
    )
    torch.ops.keel_deepseek_v41.sharded_token_logprob_topk(
        -1, 1, logits, None, top_k, lp_v, tlp_v, tid_v,
        spans, row_reqs, drafts, acc, nxt, req_cnt, mask,
    )
    torch.cuda.synchronize(device)
    lp_v_cpu = lp_v.cpu().tolist()
    for r in range(3):
        assert abs(lp_v_cpu[r] - lp_cpu[r]) < 1e-6
    for r in range(3, rows):
        assert lp_v_cpu[r] == -777.0


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or not hasattr(torch.ops.keel_deepseek_v41, "sharded_token_logprob_topk"),
    reason="CUDA + sharded_token_logprob_topk required",
)
@pytest.mark.parametrize("top_k", [20, 128])
def test_tp1_sharded_token_logprob_topk_sparse_cta_reuse(top_k: int) -> None:
    """Sparse rows (< top_k finite logits) clear trailing smem slots across CTA reuse."""
    device = torch.device("cuda:0")
    torch.manual_seed(2701 + top_k)
    # Use > kTargetCtas (1056) rows so CTAs process dense rows first and then sparse rows.
    dense_rows = 1100
    sparse_counts = [0, 1, 2, 19, 33]
    rows = dense_rows + len(sparse_counts)
    W = 4096
    logits = torch.full((rows, W), float("-inf"), dtype=torch.float32, device=device)
    logits[:dense_rows] = torch.randn((dense_rows, W), dtype=torch.float32, device=device) * 3.0
    for idx, n_fin in enumerate(sparse_counts):
        r = dense_rows + idx
        if n_fin > 0:
            cols = torch.arange(n_fin, device=device) * 7 + 3
            logits[r, cols] = torch.linspace(1.0, 5.0, n_fin, dtype=torch.float32, device=device)

    tok_t = torch.zeros((rows,), dtype=torch.int32, device=device)
    lp_out = torch.full((rows,), -999.0, dtype=torch.float32, device=device)
    tlp_out = torch.full((rows, top_k), -999.0, dtype=torch.float32, device=device)
    tid_out = torch.full((rows, top_k), -999, dtype=torch.int32, device=device)
    torch.ops.keel_deepseek_v41.sharded_token_logprob_topk(
        -1, 1, logits, tok_t, top_k, lp_out, tlp_out, tid_out
    )
    torch.cuda.synchronize(device)

    logits_cpu = logits.cpu()
    tlp_cpu = tlp_out.cpu().tolist()
    tid_cpu = tid_out.cpu().tolist()
    for idx, n_fin in enumerate(sparse_counts):
        r = dense_rows + idx
        _, ref_tops = _reference_row_scores_fp64(logits_cpu[r], 0, top_k)
        for m in range(top_k):
            rid, rlp = ref_tops[m]
            assert tid_cpu[r][m] == rid, (
                f"n_fin={n_fin} top_k={top_k} m={m} id={tid_cpu[r][m]} ref={rid}"
            )
            if math.isinf(rlp):
                assert math.isinf(tlp_cpu[r][m]) and tlp_cpu[r][m] < 0
            else:
                assert abs(tlp_cpu[r][m] - rlp) < 1e-5


def _tp4_topk_logprob_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=TP4)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    hx = -1
    try:
        hx = int(torch.ops.keel_deepseek_v41.hx_create(rank, TP4, 64, True))
        blob = torch.ops.keel_deepseek_v41.hx_export_blob(hx).cpu()
        all_blobs = [torch.empty_like(blob) for _ in range(TP4)]
        dist.all_gather(all_blobs, blob)
        torch.ops.keel_deepseek_v41.hx_import_blobs(hx, torch.cat(all_blobs, dim=0))
        dist.barrier()
        torch.ops.keel_deepseek_v41.hx_prepare(hx)
        dist.barrier()

        torch.manual_seed(20261218)
        rows = 10
        full_logits = torch.randn((rows, VOCAB), dtype=torch.float32) * 2.5
        # Cross-shard tie on row 1 (same max score across all 4 shards!)
        for q in range(TP4):
            full_logits[1, q * W_TP4 + 17] = 11.5
            full_logits[1, q * W_TP4 + 18] = 11.5
        # All -inf on row 2
        full_logits[2].fill_(float("-inf"))
        # Strictly increasing across all shards on row 3
        full_logits[3] = torch.linspace(-8.0, 8.0, VOCAB, dtype=torch.float32)

        vocab_begin = rank * W_TP4
        local_logits = (
            full_logits[:, vocab_begin : vocab_begin + W_TP4].contiguous().to(device)
        )
        spans = torch.tensor([[0, 5, 10], [5, 5, 20]], dtype=torch.int32, device=device)
        row_reqs = torch.tensor([0] * 5 + [1] * 5, dtype=torch.int32, device=device)
        drafts = torch.tensor(
            [
                [17, W_TP4 + 17, 2 * W_TP4 + 5, 3 * W_TP4 + 9, 0],
                [3 * W_TP4 + 100, 2 * W_TP4 + 200, 12, 34, 0],
            ],
            dtype=torch.int32,
            device=device,
        )
        acc = torch.tensor([3, 1], dtype=torch.int32, device=device)
        nxt = torch.tensor([3 * W_TP4 + 123, W_TP4 + 77], dtype=torch.int32, device=device)
        req_cnt = torch.tensor([2], dtype=torch.int32, device=device)
        mask = torch.tensor([1, 1], dtype=torch.uint8, device=device)

        emitted_toks = {
            0: 17,
            1: W_TP4 + 17,
            2: 2 * W_TP4 + 5,
            3: 3 * W_TP4 + 123,
            5: 3 * W_TP4 + 100,
            6: W_TP4 + 77,
        }

        for top_k in (0, 3, 16, 128):
            lp_out = torch.full((rows,), -888.0, dtype=torch.float32, device=device)
            tlp_out = (
                torch.full((rows, top_k), -888.0, dtype=torch.float32, device=device)
                if top_k > 0
                else None
            )
            tid_out = (
                torch.full((rows, top_k), -888, dtype=torch.int32, device=device)
                if top_k > 0
                else None
            )
            torch.ops.keel_deepseek_v41.sharded_token_logprob_topk(
                hx, TP4, local_logits, None, top_k, lp_out, tlp_out, tid_out,
                spans, row_reqs, drafts, acc, nxt, req_cnt, mask,
            )
            torch.cuda.synchronize(device)
            lp_cpu = lp_out.cpu().tolist()
            tlp_cpu = tlp_out.cpu().tolist() if tlp_out is not None else None
            tid_cpu = tid_out.cpu().tolist() if tid_out is not None else None

            for r in range(rows):
                if r not in emitted_toks:
                    assert lp_cpu[r] == -888.0
                    continue
                ref_sel, ref_tops = _reference_row_scores_fp64(
                    full_logits[r], emitted_toks[r], top_k
                )
                if math.isinf(ref_sel):
                    assert math.isinf(lp_cpu[r]) and lp_cpu[r] < 0
                else:
                    assert abs(lp_cpu[r] - ref_sel) < 1e-5, (
                        f"rank={rank} k={top_k} r={r} got={lp_cpu[r]} ref={ref_sel}"
                    )
                if top_k > 0 and tlp_cpu is not None and tid_cpu is not None:
                    for m in range(top_k):
                        rid, rlp = ref_tops[m]
                        assert tid_cpu[r][m] == rid, (
                            f"rank={rank} k={top_k} r={r} m={m} id={tid_cpu[r][m]} ref={rid}"
                        )
                        if math.isinf(rlp):
                            assert math.isinf(tlp_cpu[r][m]) and tlp_cpu[r][m] < 0
                        else:
                            assert abs(tlp_cpu[r][m] - rlp) < 1e-5
    finally:
        if hx >= 0:
            dist.barrier()
            torch.ops.keel_deepseek_v41.hx_close(hx)
        dist.destroy_process_group()


@pytest.mark.tp4
@pytest.mark.slow
@pytest.mark.skipif(not HAS_4_GPUS, reason="Requires 4 CUDA GPUs and native _C.so")
def test_tp4_sharded_token_logprob_topk_verify_mode() -> None:
    """3E: TP4 (GPU0..3) fused HX top-k logprobs match FP64 reference <1e-5 with exact tie-breaking."""
    port = 29740 + (os.getpid() % 1000)
    mp.spawn(_tp4_topk_logprob_worker, args=(port,), nprocs=TP4, join=True)
