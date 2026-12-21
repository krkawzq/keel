# SPDX-License-Identifier: Apache-2.0
"""GPU-side confidence-driven ragged adaptive Verify configuration and reference helpers."""

from __future__ import annotations

import math
import os
import struct
from typing import Any

import torch

from . import ops

DEFAULT_ADAPTIVE_VERIFY_MODE = "auto"
DEFAULT_ADAPTIVE_VERIFY_BUDGET_RATIO = 0.65
DEFAULT_ADAPTIVE_VERIFY_MIN_B = 32
DEFAULT_ADAPTIVE_VERIFY_MIN_K = 3

ADAPTIVE_VERIFY_VW_FEATURE = "vendor.keel.adaptive_verify_vw"
CONFIDENCE_MASS_EXT_NAME = "vendor.deepseek_v41.confidence_mass"
CONFIDENCE_MASS_EXT_LAYOUT = "v1"


def has_explicit_adaptive_verify_override() -> bool:
    """Return True when caller explicitly pinned an adaptive verify width or budget ratio via env."""
    return bool(
        os.environ.get("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_WIDTH", "").strip()
        or os.environ.get("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO", "").strip()
    )


def unpack_confidence_mass_words(w0: int, w1: int) -> tuple[int, int, int, int]:
    """Unpack two int32 words from GPU confidence_mass_out into (m3_q, m4_q, m5_q, s5_q)."""
    u0 = int(w0) & 0xFFFF_FFFF
    u1 = int(w1) & 0xFFFF_FFFF
    return (
        u0 & 0xFFFF,
        (u0 >> 16) & 0xFFFF,
        u1 & 0xFFFF,
        (u1 >> 16) & 0xFFFF,
    )


def encode_confidence_mass_payload(
    m3_q: int,
    m4_q: int,
    m5_q: int,
    s5_q: int,
    selected_k: list[int] | None = None,
) -> bytes:
    """Encode counterfactual survival mass telemetry payload for StepDone.ext."""
    if any(
        not 0 <= value <= limit
        for value, limit in zip((m3_q, m4_q, m5_q, s5_q), (30000, 40000, 50000, 10000))
    ):
        raise ValueError("confidence mass outside probability bounds")
    hdr = struct.pack("<4H", m3_q, m4_q, m5_q, s5_q)
    if selected_k:
        return hdr + bytes(selected_k)
    return hdr


def decode_confidence_mass_payload(
    payload: bytes,
) -> tuple[int, int, int, int, list[int]]:
    """Decode counterfactual survival mass payload into (m3_q, m4_q, m5_q, s5_q, selected_k)."""
    if len(payload) < 8:
        raise ValueError("confidence_mass payload shorter than 8 bytes")
    m3_q, m4_q, m5_q, s5_q = struct.unpack_from("<4H", payload, 0)
    sel_k = list(payload[8:]) if len(payload) > 8 else []
    return m3_q, m4_q, m5_q, s5_q, sel_k


def encode_optional_ext_record(schema_id: int, payload: bytes) -> bytes:
    """Encode one 8-byte aligned non-required extension TLV record."""
    if schema_id <= 0:
        return b""
    pad = (-len(payload)) & 7
    return struct.pack("<HHI", int(schema_id), 0, len(payload)) + payload + (b"\x00" * pad)


def adaptive_verify_mode() -> str:
    """Return normalized ``KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY`` mode (``'auto'``, ``'1'``, or ``'0'``)."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_CONFIDENCE_ADAPTIVE_VERIFY")
    if raw is None:
        return DEFAULT_ADAPTIVE_VERIFY_MODE
    raw = raw.strip().lower()
    if raw in ("0", "false", "no", "off"):
        return "0"
    if raw in ("1", "true", "yes", "on", "force"):
        return "1"
    return "auto"


def adaptive_verify_budget_ratio() -> float:
    """Target Verify row budget fraction relative to uniform ``B * (1 + K)``."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_BUDGET_RATIO")
    if not raw:
        return DEFAULT_ADAPTIVE_VERIFY_BUDGET_RATIO
    raw = raw.strip()
    if not raw:
        return DEFAULT_ADAPTIVE_VERIFY_BUDGET_RATIO
    try:
        val = float(raw)
    except ValueError:
        return DEFAULT_ADAPTIVE_VERIFY_BUDGET_RATIO
    return max(0.20, min(val, 0.99))


def adaptive_verify_min_batch(mode: str | None = None) -> int:
    """Minimum active batch size ``B`` for enabling adaptive Verify."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_B")
    if raw:
        raw = raw.strip()
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
    eff_mode = adaptive_verify_mode() if mode is None else mode
    return DEFAULT_ADAPTIVE_VERIFY_MIN_B if eff_mode == "auto" else 1


def adaptive_verify_min_k() -> int:
    """Minimum scheduled draft width ``K`` for enabling adaptive Verify."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_K", "").strip()
    if raw:
        try:
            return max(2, min(int(raw), ops.DRAFT_BLOCK_SIZE - 1))
        except ValueError:
            pass
    return DEFAULT_ADAPTIVE_VERIFY_MIN_K


def adaptive_verify_min_survival() -> float:
    """Optional minimum cumulative survival floor ``S_{b,j}`` (0.0 disables floor)."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_MIN_SURVIVAL", "").strip()
    if not raw:
        return 0.0
    try:
        val = float(raw)
    except ValueError:
        return 0.0
    return max(0.0, min(val, 0.999))


def adaptive_verify_width_override() -> int | None:
    """Optional explicit Verify CUDA Graph width override (e.g. ``3`` or ``4``) for A/B sweeps."""
    raw = os.environ.get("KEEL_DEEPSEEK_V41_ADAPTIVE_VERIFY_WIDTH", "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError:
        return None
    if 2 <= val <= ops.DRAFT_BLOCK_SIZE:
        return val
    return None


def confidence_head_ready(draft_model: Any, *, mode: str | None = None) -> bool:
    """Return True when ``draft_model.confidence_head`` is usable under ``mode``."""
    eff_mode = adaptive_verify_mode() if mode is None else mode
    if eff_mode == "0" or draft_model is None:
        return False
    conf_head = getattr(draft_model, "confidence_head", None)
    if conf_head is None:
        return False
    proj = getattr(conf_head, "proj", None)
    weight = getattr(proj, "weight", None)
    if weight is None or not isinstance(weight, torch.Tensor):
        return False
    if eff_mode == "auto":
        return bool(getattr(draft_model, "confidence_head_loaded", False))
    return True


def select_adaptive_verify_width(
    num_reqs: int,
    bucket_rows: int,
    sched_max_qlen: int,
    *,
    budget_ratio: float | None = None,
    width_override: int | None = None,
) -> int | None:
    """Snap target Verify row budget onto an existing precaptured ``verify_width < sched_max_qlen``."""
    if num_reqs <= 0 or bucket_rows < num_reqs:
        return None
    if sched_max_qlen < 3 or sched_max_qlen > ops.DRAFT_BLOCK_SIZE:
        return None
    override = adaptive_verify_width_override() if width_override is None else width_override
    if override is not None:
        if 2 <= override < sched_max_qlen:
            return int(override)
        return None
    ratio = adaptive_verify_budget_ratio() if budget_ratio is None else float(budget_ratio)
    desired_rows = max(num_reqs, int(round(num_reqs * sched_max_qlen * ratio)))
    target_vw = int(math.floor(desired_rows / max(1, bucket_rows) + 0.5))
    target_vw = max(2, min(target_vw, sched_max_qlen - 1))
    return target_vw if target_vw < sched_max_qlen else None


def _float_to_i32_bits(val: float) -> int:
    return struct.unpack("<i", struct.pack("<f", float(val)))[0]


def reference_adaptive_verify_plan(
    confidence_probs: torch.Tensor,
    sched_qlens: list[int],
    row_budget: int,
    *,
    min_survival: float = 0.0,
    input_source_flags: list[int] | None = None,
    draft_buffer_flag: int = 2,
) -> tuple[list[int], list[tuple[int, int]]]:
    """Exact CPU reference for prefix-closed survival-mass allocation with ``(S_{b,j}, -b, -j)`` ties.

    Returns ``(selected_k_per_req, compacted_row_origin)`` where each entry in
    ``compacted_row_origin`` is ``(req_idx, step_offset_in_req)`` with ``0`` for the anchor.
    """
    num_reqs = len(sched_qlens)
    if num_reqs == 0:
        return [], []
    probs_cpu = confidence_probs.detach().to(device="cpu", dtype=torch.float32)
    max_steps = min(int(probs_cpu.shape[1]), ops.DRAFT_BLOCK_SIZE)
    min_surv = max(0.0, min(float(min_survival), 1.0))

    candidates: list[tuple[int, int, int]] = []
    for b in range(num_reqs):
        cap_k = max(0, min(int(sched_qlens[b]) - 1, max_steps))
        is_host_override = (
            input_source_flags is not None
            and b < len(input_source_flags)
            and int(input_source_flags[b]) != int(draft_buffer_flag)
        )
        surv = 1.0
        for j in range(cap_k):
            p = 1.0 if is_host_override else float(probs_cpu[b, j].item())
            if not math.isfinite(p) or p < 0.0:
                p = 0.0
            elif p > 1.0:
                p = 1.0
            surv = struct.unpack("<f", struct.pack("<f", surv * p))[0]
            if surv >= min_surv:
                bits = _float_to_i32_bits(surv)
                # Higher survival first; tie-break by smaller request index, then smaller step.
                candidates.append((-bits, b, j))

    eff_budget = max(num_reqs, int(row_budget))
    draft_budget = max(0, eff_budget - num_reqs)
    candidates.sort()
    chosen = candidates[:draft_budget]
    selected_k = [0] * num_reqs
    for _neg_bits, b, _j in chosen:
        selected_k[b] += 1

    origins: list[tuple[int, int]] = []
    for b in range(num_reqs):
        for step in range(1 + selected_k[b]):
            origins.append((b, step))
    return selected_k, origins


def reference_counterfactual_survival_masses(
    confidence_probs: torch.Tensor,
    sched_qlens: list[int],
    *,
    input_source_flags: list[int] | None = None,
    draft_buffer_flag: int = 2,
) -> tuple[float, float, float, float]:
    """Exact CPU reference for per-request counterfactual ``(M(3)/B, M(4)/B, M(5)/B, S_5_mean)``."""
    num_reqs = len(sched_qlens)
    if num_reqs == 0:
        return 0.0, 0.0, 0.0, 0.0
    probs_cpu = confidence_probs.detach().to(device="cpu", dtype=torch.float32)
    max_steps = min(int(probs_cpu.shape[1]), ops.DRAFT_BLOCK_SIZE)
    all_survs: list[float] = []
    s5_sum = 0.0
    for b in range(num_reqs):
        cap_k = max(0, min(int(sched_qlens[b]) - 1, max_steps))
        is_host_override = (
            input_source_flags is not None
            and b < len(input_source_flags)
            and int(input_source_flags[b]) != int(draft_buffer_flag)
        )
        surv = 1.0
        last_p = 0.0
        s4 = 0.0
        s5 = 0.0
        for j in range(cap_k):
            p = 1.0 if is_host_override else float(probs_cpu[b, j].item())
            if not math.isfinite(p) or p < 0.0:
                p = 0.0
            elif p > 1.0:
                p = 1.0
            surv = struct.unpack("<f", struct.pack("<f", surv * p))[0]
            last_p = p
            if j == 3:
                s4 = surv
            if j == 4:
                s5 = surv
            all_survs.append(surv)
        if cap_k >= 5:
            s5_sum += s5
        elif cap_k == 4:
            s5_sum += min(1.0, max(0.0, s4 * last_p))
    all_survs.sort(reverse=True)
    m3 = sum(all_survs[: 2 * num_reqs]) / num_reqs
    m4 = sum(all_survs[: 3 * num_reqs]) / num_reqs
    m5 = sum(all_survs[: 4 * num_reqs]) / num_reqs
    return m3, m4, m5, s5_sum / num_reqs
