# SPDX-License-Identifier: Apache-2.0
"""CUDA graph variant dimensions and warmup policy."""

from __future__ import annotations

from typing import Any

from vllm.keel.ipc.protocol import ExecMode
from vllm.keel.runtime.env import env_str

from . import ops


def _fast_precapture_enabled() -> bool:
    raw = env_str("KEEL_DEEPSEEK_V41_PRECAPTURE_FAST", "1").lower()
    return raw not in ("0", "false", "no", "off")


def _parse_precapture_variant_dims(
    mode: ExecMode, bucket_rows: int, variant: Any
) -> tuple[int, int, tuple[Any, ...]]:
    """Return ``(total_t, block_size, feature_flags)`` for exact warmup deduplication."""
    b = int(bucket_rows)
    if mode == ExecMode.SPEC_VERIFY and isinstance(variant, tuple) and len(variant) >= 3:
        has_rec272 = bool(variant and variant[-1] == "rec272")
        v_core = variant[:-1] if has_rec272 else variant
        if v_core[-1] == "trunk_logits":
            bw = int(v_core[2])
            return b * bw, bw, (v_core[0], v_core[1], "trunk_logits", has_rec272)
        # Sampling tags follow the numeric shape, including implicit-width graphs.
        end = len(v_core)
        while end > 3 and isinstance(v_core[end - 1], str):
            end -= 1
        sampling_tags = v_core[end:]
        v_core = v_core[:end]
        ctx_regime = v_core[0]
        stoch = bool(v_core[1])
        has_q = bool(v_core[2])
        if len(v_core) == 3:
            engram, filt, bcap, bw = False, False, 0, ops.DRAFT_BLOCK_SIZE
        elif len(v_core) == 4:
            engram, filt, bcap, bw = False, False, 0, int(v_core[3])
        elif len(v_core) == 6:
            engram, filt, bcap, bw = (
                bool(v_core[3]),
                bool(v_core[4]),
                int(v_core[5]),
                ops.DRAFT_BLOCK_SIZE,
            )
        elif len(v_core) >= 7:
            engram, filt, bcap, bw = (
                bool(v_core[3]),
                bool(v_core[4]),
                int(v_core[5]),
                int(v_core[6]),
            )
        else:
            engram, filt, bcap, bw = False, False, 0, ops.DRAFT_BLOCK_SIZE
        return (
            b * max(1, bw),
            max(1, bw),
            (ctx_regime, stoch, has_q, engram, filt, bcap, has_rec272, sampling_tags),
        )
    if mode == ExecMode.DECODE and isinstance(variant, tuple):
        if len(variant) >= 4 and variant[0] == "fused_spec":
            # The graph runs a Verify trunk over the anchor and K proposals.
            block = int(variant[3]) + 1
            return b * block, block, (variant[1], "fused_spec", *variant[2:])
        ctx_regime = variant[0] if len(variant) >= 1 else 0
        engram = bool(variant[1]) if len(variant) >= 2 else False
        if variant[-1:] == ("trunk_logits",):
            return b, 1, (ctx_regime, engram, "trunk_logits")
        stoch = bool(variant[2]) if len(variant) >= 3 else False
        rest = variant[3:] if len(variant) > 3 else ()
        return b, 1, (ctx_regime, engram, stoch, rest)
    if mode == ExecMode.SPEC_DRAFT and isinstance(variant, tuple):
        spec_w = (
            int(variant[1])
            if len(variant) >= 2 and isinstance(variant[1], int)
            else ops.DRAFT_BLOCK_SIZE
        )
        return b * max(1, spec_w), max(1, spec_w), variant
    return b, 1, (variant,)
