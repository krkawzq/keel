# SPDX-License-Identifier: Apache-2.0
"""Frontier restore wire layout, codec and validation."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass


# vendor.deepseek_v41.frontier_restore (Restore scope, NodeToEngine, singleton, required, 96 bytes)
FRONTIER_RESTORE_VERSION = 1
FRONTIER_RESTORE_FMT = "<IIQQQQQQQQQQII"
FRONTIER_RESTORE_BYTES = struct.calcsize(FRONTIER_RESTORE_FMT)
FRONTIER_RESTORE_LAYOUT = (
    "<IIQQQQQQQQQQII:version,flags,source_position,restore_cursor,protected_end,"
    "late_from,early_begin,early_end,late_begin,late_end,draft_begin,draft_end,"
    "pending_c2_mask,selected_groups_mask"
)
FRONTIER_RESTORE_DIGEST = hashlib.sha256(
    f"vendor.deepseek_v41.frontier_restore:restore:{FRONTIER_RESTORE_LAYOUT}".encode()
).hexdigest()

FRONTIER_FLAG_IS_HANDOFF = 1 << 0
FRONTIER_FLAG_HAS_PENDING_C2_MASK = 1 << 1
FRONTIER_FLAG_DROP_LATE_DRAFT = 1 << 2
FRONTIER_FLAG_HAS_PRIVATE_TAIL = 1 << 3
FRONTIER_KNOWN_FLAGS = (
    FRONTIER_FLAG_IS_HANDOFF
    | FRONTIER_FLAG_HAS_PENDING_C2_MASK
    | FRONTIER_FLAG_DROP_LATE_DRAFT
    | FRONTIER_FLAG_HAS_PRIVATE_TAIL
)

FRONTIER_GROUP_EARLY = 1 << 0
FRONTIER_GROUP_LATE = 1 << 1
FRONTIER_GROUP_DRAFT = 1 << 2
FRONTIER_KNOWN_GROUPS = (
    FRONTIER_GROUP_EARLY | FRONTIER_GROUP_LATE | FRONTIER_GROUP_DRAFT
)


@dataclass(frozen=True, slots=True)
class FrontierRestoreExt:
    """Decoded 96-byte ``vendor.deepseek_v41.frontier_restore`` wire record."""

    version: int
    flags: int
    source_position: int
    restore_cursor: int
    protected_end: int
    late_from: int
    early_begin: int
    early_end: int
    late_begin: int
    late_end: int
    draft_begin: int
    draft_end: int
    pending_c2_mask: int
    selected_groups_mask: int

    @property
    def is_handoff(self) -> bool:
        return bool(self.flags & FRONTIER_FLAG_IS_HANDOFF)

    @property
    def has_pending_c2(self) -> bool:
        return bool(self.flags & FRONTIER_FLAG_HAS_PENDING_C2_MASK)

    @property
    def drop_late_draft(self) -> bool:
        return bool(self.flags & FRONTIER_FLAG_DROP_LATE_DRAFT)

    @property
    def has_private_tail(self) -> bool:
        return bool(self.flags & FRONTIER_FLAG_HAS_PRIVATE_TAIL)

    def encode(self) -> bytes:
        return struct.pack(
            FRONTIER_RESTORE_FMT,
            self.version,
            self.flags,
            self.source_position,
            self.restore_cursor,
            self.protected_end,
            self.late_from,
            self.early_begin,
            self.early_end,
            self.late_begin,
            self.late_end,
            self.draft_begin,
            self.draft_end,
            self.pending_c2_mask,
            self.selected_groups_mask,
        )


def decode_frontier_restore(payload: bytes) -> FrontierRestoreExt:
    """Decode and structurally validate a ``vendor.deepseek_v41.frontier_restore`` payload."""
    if len(payload) != FRONTIER_RESTORE_BYTES:
        raise ValueError(
            f"vendor.deepseek_v41.frontier_restore invalid length {len(payload)} != {FRONTIER_RESTORE_BYTES}"
        )
    fr = FrontierRestoreExt(*struct.unpack(FRONTIER_RESTORE_FMT, payload))
    if fr.version != FRONTIER_RESTORE_VERSION:
        raise ValueError(f"vendor.deepseek_v41.frontier_restore unsupported version {fr.version}")
    if fr.flags & ~FRONTIER_KNOWN_FLAGS:
        raise ValueError(f"vendor.deepseek_v41.frontier_restore unknown flags {fr.flags:#x}")
    if fr.selected_groups_mask & ~FRONTIER_KNOWN_GROUPS:
        raise ValueError(
            f"vendor.deepseek_v41.frontier_restore unknown groups {fr.selected_groups_mask:#x}"
        )
    if (
        fr.early_begin > fr.early_end
        or fr.late_begin > fr.late_end
        or fr.draft_begin > fr.draft_end
    ):
        raise ValueError("vendor.deepseek_v41.frontier_restore inverted group range")
    if fr.has_private_tail != (fr.restore_cursor > fr.protected_end):
        raise ValueError("vendor.deepseek_v41.frontier_restore private tail flag mismatch")
    if fr.has_pending_c2:
        if (fr.restore_cursor % 2) == 0 or fr.pending_c2_mask == 0:
            raise ValueError("vendor.deepseek_v41.frontier_restore invalid pending_c2_mask")
        if fr.restore_cursor != fr.source_position:
            raise ValueError(
                "vendor.deepseek_v41.frontier_restore pending C2 requires cursor == source_position"
            )
    elif fr.pending_c2_mask != 0:
        raise ValueError("vendor.deepseek_v41.frontier_restore non-zero pending_c2_mask without flag")

    if fr.is_handoff:
        if fr.drop_late_draft:
            raise ValueError("vendor.deepseek_v41.frontier_restore handoff cannot drop Late/Draft")
        if fr.source_position != fr.restore_cursor:
            raise ValueError(
                "vendor.deepseek_v41.frontier_restore handoff requires source_position == cursor"
            )
        for beg, end, bit in (
            (fr.early_begin, fr.early_end, FRONTIER_GROUP_EARLY),
            (fr.late_begin, fr.late_end, FRONTIER_GROUP_LATE),
            (fr.draft_begin, fr.draft_end, FRONTIER_GROUP_DRAFT),
        ):
            if end > fr.restore_cursor:
                raise ValueError("vendor.deepseek_v41.frontier_restore handoff range exceeds cursor")
            if beg < end:
                if end != fr.restore_cursor or not (fr.selected_groups_mask & bit):
                    raise ValueError("vendor.deepseek_v41.frontier_restore handoff group mismatch")
            elif fr.selected_groups_mask & bit:
                raise ValueError("vendor.deepseek_v41.frontier_restore empty group marked selected")
    else:
        if fr.late_from < fr.restore_cursor:
            raise ValueError("vendor.deepseek_v41.frontier_restore late_from precedes cursor")
        if fr.drop_late_draft and (
            (fr.selected_groups_mask & (FRONTIER_GROUP_LATE | FRONTIER_GROUP_DRAFT))
            or fr.late_begin != fr.late_from
            or fr.late_end != fr.late_from
            or fr.draft_begin != fr.late_from
            or fr.draft_end != fr.late_from
        ):
            raise ValueError(
                "vendor.deepseek_v41.frontier_restore dropped Late/Draft must be empty at late_from"
            )
        for beg, end, bit, allow_late_anchor in (
            (fr.early_begin, fr.early_end, FRONTIER_GROUP_EARLY, False),
            (fr.late_begin, fr.late_end, FRONTIER_GROUP_LATE, True),
            (fr.draft_begin, fr.draft_end, FRONTIER_GROUP_DRAFT, True),
        ):
            if beg < end:
                if end != fr.restore_cursor or not (fr.selected_groups_mask & bit):
                    raise ValueError(
                        "vendor.deepseek_v41.frontier_restore non-empty group must end at cursor"
                    )
            else:
                if fr.selected_groups_mask & bit:
                    raise ValueError("vendor.deepseek_v41.frontier_restore empty group marked selected")
                valid_anchor = beg == fr.restore_cursor or (
                    allow_late_anchor and beg == fr.late_from
                )
                if not valid_anchor:
                    raise ValueError("vendor.deepseek_v41.frontier_restore invalid empty group anchor")
    return fr


def validate_frontier_restore(
    fr: FrontierRestoreExt,
    *,
    prompt_len: int,
    cursor_c: int,
    protected_r: int,
    handoff: bool,
    has_snapshot: bool,
    sliding_window: int,
    expected_c2_mask: int,
    has_draft: bool,
) -> None:
    """Validate a decoded ``FrontierRestoreExt`` against outer ``RestoreOp`` and model config."""
    if fr.restore_cursor != cursor_c or fr.protected_end != protected_r:
        raise ValueError("vendor.deepseek_v41.frontier_restore cursor/protected mismatch with RestoreOp")
    if fr.is_handoff != bool(handoff):
        raise ValueError("vendor.deepseek_v41.frontier_restore handoff flag mismatch with RestoreOp")
    if has_snapshot:
        if fr.restore_cursor > fr.source_position:
            raise ValueError("vendor.deepseek_v41.frontier_restore restore_cursor exceeds source_position")
    elif fr.selected_groups_mask != 0 or fr.has_pending_c2:
        raise ValueError("vendor.deepseek_v41.frontier_restore selects frontier state without snapshot")
    if not has_draft and (fr.selected_groups_mask & FRONTIER_GROUP_DRAFT):
        raise ValueError("vendor.deepseek_v41.frontier_restore selects Draft group when draft is disabled")
    if not handoff:
        if prompt_len <= 0 or cursor_c >= prompt_len:
            raise ValueError("vendor.deepseek_v41.frontier_restore violates new-request P-1 rule")
        if fr.late_from > prompt_len:
            raise ValueError("vendor.deepseek_v41.frontier_restore late_from exceeds prompt_len")
    elif cursor_c != prompt_len or fr.late_from != cursor_c:
        raise ValueError("vendor.deepseek_v41.frontier_restore handoff must resume the prompt cut")
    if expected_c2_mask and cursor_c % 2 and (
        not fr.has_pending_c2 or fr.pending_c2_mask != expected_c2_mask
    ):
        raise ValueError(
            "vendor.deepseek_v41.frontier_restore odd cursor requires complete pending C2 "
            f"(cursor={cursor_c}, handoff={handoff}, expected={expected_c2_mask:#x}, "
            f"received={fr.pending_c2_mask:#x})"
        )
    if sliding_window > 0:
        for beg, end in (
            (fr.early_begin, fr.early_end),
            (fr.late_begin, fr.late_end),
            (fr.draft_begin, fr.draft_end),
        ):
            if end - beg > sliding_window:
                raise ValueError(
                    "vendor.deepseek_v41.frontier_restore group interval exceeds sliding_window"
                )
