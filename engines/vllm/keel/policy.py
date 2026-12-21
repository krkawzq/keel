# SPDX-License-Identifier: Apache-2.0
"""Model-provided decoders for negotiated generation extensions."""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.keel.runtime.extensions import Policy


def _deepseek_reasoning(result: Policy, raw: bytes, vocab: int) -> None:
    start, end, budget = struct.unpack("<III", raw)
    if start > 1 or end >= vocab:
        raise ValueError("invalid reasoning policy")
    result.starts_in_reasoning = bool(start)
    result.thinking_end_token_id = end
    result.thinking_budget = None if budget == 0xFFFFFFFF else budget


GENERATION_DECODERS = {"vendor.deepseek_v41.reasoning": _deepseek_reasoning}
