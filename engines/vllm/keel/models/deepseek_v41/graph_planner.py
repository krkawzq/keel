# SPDX-License-Identifier: Apache-2.0
"""Bucket ladders and reachable CUDA graph shapes for negotiated role limits."""

from __future__ import annotations

from typing import Any

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.runtime.env import env_int, env_str

from . import ops
from .kernel_types import StepBucket


def _parse_precapture_temperatures(
    temperatures: tuple[float, ...] | None,
) -> tuple[float, ...]:
    """Return startup precapture temperatures.

    Cover greedy and stochastic requests by default. Set
    ``KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC=0`` for greedy-only capture.
    """
    if temperatures is not None:
        return tuple(float(t) for t in temperatures)
    raw = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC", "1").lower()
    if raw in ("0", "false", "no", "off"):
        return (0.0,)
    return (0.0, 0.6)


def precapture_banned_count() -> int:
    return max(0, env_int("KEEL_DEEPSEEK_V41_PRECAPTURE_BANNED_COUNT"))


def _parse_precapture_stochastic_max_bucket() -> int | None:
    """Optional upper bucket bound for stochastic precapture (None = cover all buckets)."""
    raw = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC_MAX_BUCKET")
    if not raw:
        return None
    val = int(raw)
    return val if val > 0 else None


def _temps_for_bucket(
    precapture_temps: tuple[float, ...],
    bucket_rows: int,
    max_stoch_bucket: int | None,
) -> tuple[float, ...]:
    if max_stoch_bucket is None or bucket_rows <= max_stoch_bucket:
        return precapture_temps
    greedy_only = tuple(t for t in precapture_temps if float(t) <= 0.0)
    return greedy_only or (0.0,)


DEFAULT_ADAPTIVE_SPEC_TIERS: tuple[tuple[int, int], ...] = (
    (96, 4),
    (384, 3),
    (512, 2),
)
DEFAULT_PREFILL_WARMUP_CHUNKS: tuple[int, ...] = (256, 2048, 4096, 8192, 16384)
DEFAULT_REGIME0_MAX_BUCKET: int = 32


def _parse_precapture_regime0_max_bucket() -> int:
    """Upper bucket bound for capturing short-context ``ctx_regime=0`` graphs.

    For buckets above this threshold (default ``32``), ``L <= index_topk`` batches
    route cleanly to the precaptured ``ctx_regime=1`` graph with zero runtime captures.
    """
    raw = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_REGIME0_MAX_BUCKET")
    if not raw:
        return DEFAULT_REGIME0_MAX_BUCKET
    return max(0, int(raw))


def _effective_ctx_regimes_for_bucket(
    ctx_regimes: tuple[int, ...],
    bucket_rows: int,
    regime0_max_bucket: int,
) -> tuple[int, ...]:
    if (
        bucket_rows > regime0_max_bucket
        and 0 in ctx_regimes
        and (1 in ctx_regimes or 2 in ctx_regimes)
    ):
        return tuple(r for r in ctx_regimes if r != 0)
    return ctx_regimes


def plan_adaptive_widths(engine):
    if env_str("KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS"):
        return None
    plan = getattr(engine, "plan", None) or {}
    pairs = plan.get("adaptive_spec_widths")
    if pairs is None and isinstance(plan.get("extensions"), dict):
        pairs = plan["extensions"].get("adaptive_spec_widths")
    pairs = pairs or getattr(engine, "adaptive_spec_widths", None)
    if pairs:
        return ",".join(f"{int(b)}:{int(w)}" for b, w in pairs)
    return None


def _parse_adaptive_spec_tiers(
    raw: str | None = None,
    *,
    max_spec_tokens: int,
) -> tuple[tuple[int, int], ...] | None:
    """Parse ``KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS`` (e.g. ``"96:4,384:3,512:2"``).

    Returns sorted ascending ``((max_batch, width), ...)`` pairs with each width
    clamped to ``[1, max_spec_tokens]``, or ``None`` when explicitly disabled
    (``"0"``, ``"off"``, ``"false"``, ``"none"``).
    """
    max_w = max(1, int(max_spec_tokens))
    val = env_str("KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS") if raw is None else raw
    s = val.strip()
    if s.lower() in ("0", "false", "no", "off", "none"):
        return None
    if not s:
        return tuple((mb, max(1, min(w, max_w))) for mb, w in DEFAULT_ADAPTIVE_SPEC_TIERS)
    by_batch: dict[int, int] = {}
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(
                f"Invalid KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS entry {part!r}; expected 'max_batch:width'"
            )
        b_str, w_str = part.split(":", 1)
        mb = int(b_str.strip())
        w = int(w_str.strip())
        if mb <= 0 or w < 0:
            raise ValueError(
                f"Invalid KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS entry {part!r}; values must be > 0"
            )
        if w == 0:
            continue
        by_batch[mb] = max(1, min(w, max_w))
    if not by_batch:
        return tuple((mb, max(1, min(w, max_w))) for mb, w in DEFAULT_ADAPTIVE_SPEC_TIERS)
    return tuple(sorted(by_batch.items(), key=lambda kv: kv[0]))


def _adaptive_width_for_num_reqs(
    num_reqs: int,
    tiers: tuple[tuple[int, int], ...],
    max_spec_tokens: int,
) -> int:
    """Return active draft spec width ``K`` for a live request count ``num_reqs``."""
    max_w = max(1, int(max_spec_tokens))
    n = max(1, int(num_reqs))
    for max_b, w in tiers:
        if n <= max_b:
            return max(1, min(int(w), max_w))
    return max(1, min(int(tiers[-1][1]), max_w))


def _bucket_prev_map(buckets: list[int]) -> dict[int, int]:
    """Map each bucket ``B`` in ascending order to its predecessor (or ``0`` for the smallest)."""
    asc = sorted({int(r) for r in buckets if int(r) > 0})
    prev_map: dict[int, int] = {}
    prev = 0
    for r in asc:
        prev_map[r] = prev
        prev = r
    return prev_map


def _fast_k5_max_batch() -> int:
    return env_int("KEEL_DEEPSEEK_V41_FAST_K5_MAX_BUCKET", 12)


def reachable_draft_widths_for_bucket(
    bucket_rows: int,
    *,
    prev_bucket: int,
    max_seqs: int,
    max_spec_tokens: int,
    tiers: tuple[tuple[int, int], ...] | None,
) -> tuple[int, ...]:
    """Return exact descending ``SpecDraft`` widths reachable at padded bucket ``bucket_rows``.

    Cancellation occurs after draft, so ``SpecDraft`` at bucket ``B`` only runs for live
    request counts ``n in (prev_bucket, min(B, max_seqs)]``. Any smaller near-EOS width
    requested at runtime is promoted cleanly via ``find_captured_draft_width``.
    """
    max_w = max(1, int(max_spec_tokens))
    dynk_k2 = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_DYNK_K2", "0").lower() not in (
        "", "0", "false", "no", "off"
    )
    fast_k5_max_b = _fast_k5_max_batch()
    if tiers is None:
        widths = {max_w}
        if dynk_k2 and int(bucket_rows) <= 128 and max_w >= 2:
            widths.add(2)
        return tuple(sorted(widths, reverse=True))
    limit_seqs = max(1, int(max_seqs))
    lo = max(1, int(prev_bucket) + 1)
    hi = min(int(bucket_rows), limit_seqs)
    if lo > hi:
        lo = hi = min(int(bucket_rows), limit_seqs)
    widths = {
        _adaptive_width_for_num_reqs(n, tiers, max_w)
        for n in range(lo, hi + 1)
    }
    if max_w >= ops.DRAFT_BLOCK_SIZE and lo <= fast_k5_max_b:
        widths.add(ops.DRAFT_BLOCK_SIZE)
    if dynk_k2 and int(bucket_rows) <= 128 and max_w >= 2:
        widths.add(2)
    return tuple(sorted(widths, reverse=True)) or (max_w,)


def reachable_verify_block_sizes_for_bucket(
    bucket_rows: int,
    *,
    prev_bucket: int,
    max_seqs: int,
    max_batch_tokens: int,
    max_spec_tokens: int,
    tiers: tuple[tuple[int, int], ...] | None,
    include_drain_widths: bool = True,
    max_host_verify_tokens: int | None = None,
) -> tuple[int, ...]:
    """Return cancellation- and drain-safe descending ``SpecVerify`` block sizes (``K + 1``) for ``bucket_rows``.

    A batch drafted at ``n_draft`` with width ``K(n_draft)`` may lose requests to
    cancellation before ``SpecVerify``, shrinking to ``n_verify <= n_draft``. Bucket ``B``
    serves ``n_verify >= prev_bucket + 1``, so any ``K`` produced by ``n_draft`` in
    ``[prev_bucket + 1, max_seqs]`` (equivalently ``prev_bucket + 1 <= max_batch_for(K)``)
    is reachable at ``B``. Larger buckets therefore never capture unreachable high-K graphs.

    When ``include_drain_widths`` is True, all smaller drain widths ``2..=max(block_sizes)``
    (``K in 1..=max_k(B)``) are also included so near-``max_tokens`` batches draining at
    reduced ``K`` (e.g. ``SPEC_VERIFY(B=15, K=1)`` in bucket ``16``) never miss precaptured
    graphs regardless of ``bucket_rows``.
    """
    max_w = max(1, int(max_spec_tokens))
    max_host_w = max(
        max_w,
        min(
            int(max_host_verify_tokens) if max_host_verify_tokens is not None else max_w,
            ops.MAX_VERIFY_SPEC_TOKENS,
        ),
    )
    max_vw_cap = ops.MAX_VERIFY_WIDTH
    max_bs = max(2, min(max_host_w + 1, max_vw_cap))
    max_bt = max(1, int(max_batch_tokens))
    b = int(bucket_rows)
    if b <= 0 or b * 2 > max_bt:
        return ()

    if tiers is None:
        cand_ks = {max_w}
    else:
        limit_seqs = max(1, int(max_seqs))
        n_min = min(max(1, int(prev_bucket) + 1), limit_seqs)
        cand_ks = {
            _adaptive_width_for_num_reqs(n_draft, tiers, max_w)
            for n_draft in range(n_min, limit_seqs + 1)
        }
        fast_k5_max_b = _fast_k5_max_batch()
        if max_w >= ops.DRAFT_BLOCK_SIZE and n_min <= fast_k5_max_b:
            cand_ks.add(ops.DRAFT_BLOCK_SIZE)

    block_sizes = {max(2, min(k + 1, ops.DRAFT_BLOCK_SIZE + 1)) for k in cand_ks}
    if include_drain_widths and block_sizes:
        block_sizes.update(range(2, max(block_sizes) + 1))
    # Precapture wide Host Suffix verify blocks (vw = max_host_w + 1, e.g. 8) on low-concurrency
    # buckets (B <= 8) where host suffix verification runs inside CUDA Graphs.
    if max_host_w > ops.DRAFT_BLOCK_SIZE and b <= 8 and b * (max_host_w + 1) <= max_bt:
        block_sizes.add(max_host_w + 1)

    valid = sorted((bs for bs in block_sizes if b * bs <= max_bt), reverse=True)
    if not valid:
        clamped_bs = max(2, min(max_bs, max_bt // b))
        valid = [clamped_bs]
    return tuple(valid)


def _resolve_prefill_warmup_chunks(
    chunk_sizes: tuple[int, ...] | None,
    max_batch_tokens: int,
) -> list[int]:
    """Filter Prefill warmup chunk sizes to ``<= max_batch_tokens`` and deduplicate (descending)."""
    max_bt = max(1, int(max_batch_tokens))
    raw_chunks = chunk_sizes if chunk_sizes is not None else DEFAULT_PREFILL_WARMUP_CHUNKS
    filtered = {int(c) for c in raw_chunks if 0 < int(c) <= max_bt}
    if not filtered and any(int(c) > 0 for c in raw_chunks):
        filtered = {max_bt}
    return sorted(filtered, reverse=True)


def _parse_precapture_spec_widths(
    spec_widths: tuple[int, ...] | None,
    *,
    max_spec_tokens: int | None = None,
) -> tuple[int, ...]:
    max_w = max(
        1,
        int(max_spec_tokens) if max_spec_tokens is not None else (ops.DRAFT_BLOCK_SIZE - 1),
    )
    default_w = max_w
    if spec_widths is not None:
        vals = tuple(
            sorted(
                {max(1, min(int(w), max_w)) for w in spec_widths},
                reverse=True,
            )
        )
        return vals or (default_w,)
    raw = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_SPEC_WIDTHS")
    if not raw:
        return (default_w,)
    parsed: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if part:
            parsed.append(max(1, min(int(part), max_w)))
    return tuple(sorted(set(parsed), reverse=True)) or (default_w,)


def _should_precapture_engram(engine: Any, include_engram: bool | None) -> bool:
    engram_ctrl = getattr(engine.model, "engram", None) if engine.model is not None else None
    engram_ready = bool(engram_ctrl is not None and getattr(engram_ctrl, "enabled", False))
    if not engram_ready:
        return False
    if include_engram is not None:
        return bool(include_engram)
    raw = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_ENGRAM", "1").lower()
    return raw not in ("0", "false", "no", "off")


def _build_continuous_bucket_ladder(limit: int) -> list[int]:
    """Build the continuous CUDA Graph bucket ladder up to ``limit``.

    Default dense ladder (``KEEL_DEEPSEEK_V41_GRAPH_LADDER=dense``, default):
    - ``1..8`` step 1 (8 buckets)
    - ``10..48`` step 2
    - ``52..128`` step 4
    - ``136..256`` step 8
    - ``272..512`` step 16 (80 buckets through 512)
    - ``> 512``: step 16 up to 1024, step 32 up to 2048, etc. (``octave_lo // 32``)

    Set ``KEEL_DEEPSEEK_V41_GRAPH_LADDER=compact`` to opt into the 28-bucket ladder
    (20 up to 128, 24 up to 256, 28 up to 512), or ``KEEL_DEEPSEEK_V41_GRAPH_BUCKETS``
    for an explicit CSV override.
    """
    cap = max(1, int(limit))
    raw_override = env_str("KEEL_DEEPSEEK_V41_GRAPH_BUCKETS")
    if raw_override:
        parsed = sorted(
            {
                int(part.strip())
                for part in raw_override.split(",")
                if part.strip() and 0 < int(part.strip()) <= cap
            }
        )
        if parsed:
            if parsed[-1] < cap:
                parsed.append(cap)
            return parsed

    ladder_mode = env_str("KEEL_DEEPSEEK_V41_GRAPH_LADDER", "dense").lower()
    if ladder_mode == "compact":
        ladder: list[int] = [
            1, 2, 3, 4, 6, 8,
            12, 16, 20, 24, 28, 32,
            40, 48, 56, 64,
            80, 96, 112, 128,
            160, 192, 224, 256,
            320, 384, 448, 512,
        ]
        octave_lo = 512
        while octave_lo < cap:
            step = octave_lo // 4
            hi = octave_lo * 2
            for r in range(octave_lo + step, hi + 1, step):
                if r > cap:
                    break
                ladder.append(r)
            octave_lo = hi
    else:
        ladder = [
            *range(1, 9, 1),
            *range(10, 49, 2),
            *range(52, 129, 4),
            *range(136, 257, 8),
            *range(272, 513, 16),
        ]
        octave_lo = 512
        while octave_lo < cap:
            step = max(16, octave_lo // 32)
            hi = octave_lo * 2
            for r in range(octave_lo + step, hi + 1, step):
                if r > cap:
                    break
                ladder.append(r)
            octave_lo = hi

    rows = [r for r in ladder if r <= cap]
    if not rows or rows[-1] < cap:
        rows.append(cap)
    return rows


def _default_buckets(self) -> list[StepBucket]:
    rows, members = self._role_limits.get(
        "consume", (self.max_batch_tokens, self.max_seqs)
    )
    decode_max_reqs = min(members, max(1, rows))
    full_rows = self._build_continuous_bucket_ladder(decode_max_reqs)
    has_draft = bool(
        self.enable_draft and self.cfg is not None and self.cfg.num_draft_layers > 0
    )
    # Reserve the extra half-steps for speculative graphs. Decode uses a
    # four-row stride above 32 and a power-of-two tail on draft workers.
    explicit = env_str("KEEL_DEEPSEEK_V41_GRAPH_BUCKETS")
    decode_rows = [
        r for r in full_rows
        if explicit or r == decode_max_reqs or r not in (34, 38, 42, 46)
    ]
    if has_draft and not explicit:
        dense_cap = max(1, env_int("KEEL_DEEPSEEK_V41_DECODE_DENSE_MAX_BUCKET", 64))
        pruned_decode = [r for r in decode_rows if r <= dense_cap]
        raw_stoch_cap = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_STOCHASTIC_MAX_BUCKET")
        if raw_stoch_cap:
            stoch_cap = int(raw_stoch_cap)
            if dense_cap < stoch_cap < decode_max_reqs:
                pruned_decode.append(stoch_cap)
        p2 = 64
        while p2 < decode_max_reqs:
            if p2 > dense_cap:
                pruned_decode.append(p2)
            p2 *= 2
        if decode_max_reqs > dense_cap and (
            not pruned_decode or pruned_decode[-1] < decode_max_reqs
        ):
            pruned_decode.append(decode_max_reqs)
        decode_rows = sorted(set(pruned_decode))
    buckets = [
        StepBucket(mode=ExecMode.DECODE, rows=decode_rows, contexts=[]),
    ]
    if has_draft:
        verify_max_reqs = min(members, max(1, rows // 2))
        verify_rows = [r for r in full_rows if r <= verify_max_reqs]
        if not verify_rows or verify_rows[-1] < verify_max_reqs:
            verify_rows.append(verify_max_reqs)
        if not explicit:
            max_spec_cfg = int(getattr(self.cfg, "max_spec_tokens", 4))
            tiers = _parse_adaptive_spec_tiers(
                plan_adaptive_widths(self), max_spec_tokens=max_spec_cfg
            )
            if tiers:
                max_bt = max(1, rows)
                vr_set = set(verify_rows)
                for tier_max_b, tier_k in tiers:
                    vw = max(2, min(int(tier_k) + 1, ops.DRAFT_BLOCK_SIZE + 1))
                    b_bound = min(int(tier_max_b), verify_max_reqs, max_bt // vw)
                    if b_bound >= 1:
                        vr_set.add(b_bound)
                verify_rows = sorted(vr_set)
        buckets.append(
            StepBucket(mode=ExecMode.SPEC_DRAFT, rows=list(verify_rows), contexts=[])
        )
        buckets.append(
            StepBucket(mode=ExecMode.SPEC_VERIFY, rows=verify_rows, contexts=[])
        )
    return buckets
