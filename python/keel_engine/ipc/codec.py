# SPDX-License-Identifier: Apache-2.0
# Modified from the Apache-2.0 Keel integration. See NOTICE.
"""Binary wire codec for all 16 Keel SHM ring message families, unified 8-byte
extension envelope, and standard `std.*` codecs — byte-for-byte identical to
`keel-engine-protocol` and `include/keel_engine_ipc.h`.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from typing import Any

from keel_engine.ipc import schema_constants as sc
from keel_engine.ipc.protocol import (
    AccessRights,
    AuxItemStatus,
    CacheEventKind,
    CacheMedium,
    CacheSyncOp,
    CancelReason,
    ChainResultKind,
    ExecMode,
    ExecutionRole,
    FaultDomain,
    FaultScope,
    FinishReason,
    InputSource,
    MemberStatus,
    MutationStatus,
    OpStatusKind,
    RequestOutcome,
    StepAction,
    StepShape,
    StorageMode,
    StructuredFailure,
    ThrottleState,
    TransferOp,
    TransferStatus,
)
from keel_engine.ipc.schema_constants import (
    AUX_DONE_FLAGS_READERS_RELEASED,
    CACHE_EVENT_FLAGS_GAP_RESET,
    CACHE_EVENT_FLAGS_HAS_PARENT_KEY,
    CONTINUATION_FLAGS_HAS_PENDING_SCORE,
    CONTINUATION_FLAGS_HAS_PENDING_TOKEN,
    CONTINUATION_FLAGS_HISTORY_IN_SLICE,
    CONTINUATION_FLAGS_LOOKBACK_INCLUDES_PENDING,
    EXT_ALIGN,
    EXT_FLAG_REQUIRED,
    EXT_HDR_BYTES,
    FINISH_REASON_NONE,
    KEEL_ARTIFACT_KEY_BYTES,
    KEEL_ARTIFACT_SPAN_BYTES,
    KEEL_ATTEMPT_ID_BYTES,
    KEEL_AUX_CANCEL_BYTES,
    KEEL_AUX_DONE_HDR_BYTES,
    KEEL_AUX_ITEM_RESULT_BYTES,
    KEEL_AUX_SUBMIT_HDR_BYTES,
    KEEL_BUFFER_SLICE_BYTES,
    KEEL_CACHE_EVENT_HDR_BYTES,
    KEEL_CACHE_SYNC_HDR_BYTES,
    KEEL_CONTINUATION_HDR_BYTES,
    KEEL_CREDIT_BYTES,
    KEEL_GEN_SPEC_HDR_BYTES,
    KEEL_OP_ACQUIRE_HDR_BYTES,
    KEEL_OP_MAP_PAGES_HDR_BYTES,
    KEEL_OP_RELEASE_HDR_BYTES,
    KEEL_OP_RESTORE_HDR_BYTES,
    KEEL_OP_SAVE_HDR_BYTES,
    KEEL_OP_STATUS_BYTES,
    KEEL_PRESSURE_HDR_BYTES,
    KEEL_REQ_CANCEL_BYTES,
    KEEL_REQ_DECISION_HDR_BYTES,
    KEEL_REQ_DELTA_HDR_BYTES,
    KEEL_REQ_END_HDR_BYTES,
    KEEL_REQ_START_HDR_BYTES,
    KEEL_SAVE_TARGET_BYTES,
    KEEL_SCORE_TOKEN_HDR_BYTES,
    KEEL_SLOT_OP_HDR_BYTES,
    KEEL_SLOT_REF_BYTES,
    KEEL_SNAPSHOT_REF_BYTES,
    KEEL_SPAN_ENTRY_BYTES,
    KEEL_STD_ARTIFACT_SPAN_HDR_BYTES,
    KEEL_STD_CONSTRAINT_HDR_BYTES,
    KEEL_STD_CONTROL_GATE_EDGE_BYTES,
    KEEL_STD_CONTROL_GATE_HDR_BYTES,
    KEEL_STD_GEN_STATE_BYTES,
    KEEL_STD_MIN_P_BYTES,
    KEEL_STD_PENALTIES_BYTES,
    KEEL_STD_SCORES_REQ_BYTES,
    KEEL_STD_SCORES_RES_HDR_BYTES,
    KEEL_STD_TOKEN_FILTER_HDR_BYTES,
    KEEL_STD_WRITE_RECEIPT_HDR_BYTES,
    KEEL_STEP_DONE_HDR_BYTES,
    KEEL_STEP_HDR_BYTES,
    KEEL_STEP_MEMBER_BYTES,
    KEEL_STEP_MEMBER_RESULT_HDR_BYTES,
    KEEL_STEP_SUBMIT_HDR_BYTES,
    KEEL_TOKEN_SCORE_PAIR_BYTES,
    KEEL_TRANSFER_CMD_HDR_BYTES,
    KEEL_TRANSFER_RANGE_BYTES,
    KEEL_TRANSFER_RES_HDR_BYTES,
    KEEL_TRANSFER_RESULT_HDR_BYTES,
    KEEL_WRITE_RECEIPT_BYTES,
    MEMBER_FLAGS_DEPENDENT_POS,
    MEMBER_FLAGS_SAMPLE,
    MEMBER_FLAGS_SCORES,
    PRESSURE_FLAGS_HAS_FREE_BLOCKS,
    PRESSURE_FLAGS_HAS_FREE_BYTES,
    RESTORE_FLAGS_DROP_STALE_MAPPINGS,
    RESTORE_FLAGS_HANDOFF,
    RESTORE_FLAGS_HAS_PENDING_SCORE,
    RESTORE_FLAGS_HAS_PENDING_TOKEN,
    RING_TAG_AUX_CANCEL,
    RING_TAG_AUX_DONE,
    RING_TAG_AUX_SUBMIT,
    RING_TAG_CACHE_EVENT,
    RING_TAG_CACHE_SYNC,
    RING_TAG_CREDIT,
    RING_TAG_PADDING,
    RING_TAG_PRESSURE,
    RING_TAG_REQUEST_CANCEL,
    RING_TAG_REQUEST_DECISION,
    RING_TAG_REQUEST_DELTA,
    RING_TAG_REQUEST_END,
    RING_TAG_REQUEST_START,
    RING_TAG_STEP_DONE,
    RING_TAG_STEP_SUBMIT,
    RING_TAG_TRANSFER_COMMAND,
    RING_TAG_TRANSFER_RESULT,
    SAVE_FLAGS_HANDOFF,
    SLOT_OP_ACQUIRE,
    SLOT_OP_MAP_PAGES,
    SLOT_OP_RELEASE,
    SLOT_OP_RESTORE,
    SLOT_OP_SAVE,
    TOKEN_SOURCE_BUFFER_SLICE,
    TOKEN_SOURCE_INLINE,
    UNKNOWN_COUNT_U32,
    UNKNOWN_COUNT_U64,
)

# ---------------------------------------------------------------------------
# Struct Formats (all checked against generated schema_constants sizes)
# ---------------------------------------------------------------------------

_EXT_HDR = struct.Struct("<HHI")
_SLOT_REF = struct.Struct("<II")
_ATTEMPT_ID = struct.Struct("<QQIIII")
_BUFFER_SLICE = struct.Struct("<IIQQ")
_GEN_SPEC_HDR = struct.Struct("<QQIffiIIII")
_SCORE_TOKEN_HDR = struct.Struct("<fHH")
_TOKEN_SCORE_PAIR = struct.Struct("<If")
_ARTIFACT_SPAN = struct.Struct("<16sIIII")
_SPAN_ENTRY = struct.Struct("<QQQ")
_SNAPSHOT_REF = struct.Struct("<HBBIIIQQ")
_SAVE_TARGET = struct.Struct("<HBBIIIQQ")
_STEP_SUBMIT_HDR = struct.Struct("<QIIII")
_SLOT_OP_HDR = struct.Struct("<HHIII")
_OP_ACQUIRE_HDR = struct.Struct("<QQQIIIIBBHI")
_OP_MAP_PAGES_HDR = struct.Struct("<HBBIIIII")
_OP_RESTORE_HDR = struct.Struct("<QQQQQIIIfIIII")
_OP_SAVE_HDR = struct.Struct("<QIIII")
_OP_RELEASE_HDR = struct.Struct("<II")
_STEP_HDR = struct.Struct("<HHIIIQIHHIIII")
_STEP_MEMBER = struct.Struct("<IIBBBBHHQQQIIIIIIII")
_STEP_DONE_HDR = struct.Struct("<QIIIIII")
_OP_STATUS = struct.Struct("<IIIB3sII")
_WRITE_RECEIPT = struct.Struct("<IIIIHHIQ")
_STEP_MEMBER_RESULT_HDR = struct.Struct("<IIQHBBIIIII")
_CONTINUATION_HDR = struct.Struct("<QQIIIIQQQQQ32sIIIfIIIIII")
_TRANSFER_RES_HDR = struct.Struct("<QQIIII")
_REQ_START_HDR = struct.Struct("<QQQIIIIBBBBiQQQIIIIIIII")
_REQ_DECISION_HDR = struct.Struct("<QBBBBB3sIIII")
_REQ_CANCEL = struct.Struct("<QII")
_REQ_DELTA_HDR = struct.Struct("<QQQIIIIII")
_CREDIT = struct.Struct("<QQQ")
_REQ_END_HDR = struct.Struct("<QQQQQQIBBBBBBHIIIII")
_ARTIFACT_KEY = struct.Struct("<16s32s16s16s")
_AUX_SUBMIT_HDR = struct.Struct("<QHHIIIIIII")
_AUX_ITEM_RESULT = struct.Struct("<16sBB2xIQQ")
_AUX_DONE_HDR = struct.Struct("<QIIII")
_TRANSFER_RANGE = struct.Struct("<HHIIIIIQQQQ")
_TRANSFER_CMD_HDR = struct.Struct("<QQBBHIII32sQIIII")
_TRANSFER_RESULT_HDR = struct.Struct("<QQBBBBBBHII32sQIIII")
_CACHE_SYNC_HDR = struct.Struct("<QQB3sIII")
_CACHE_EVENT_HDR = struct.Struct("<QQBBHIII32sIIII")
_AUX_CANCEL = struct.Struct("<QII")
_PRESSURE_HDR = struct.Struct("<QQIIIBBHQQQQII")

_STD_PENALTIES = struct.Struct("<fffB3s")
_STD_MIN_P = struct.Struct("<fI")
_STD_TOKEN_FILTER_HDR = struct.Struct("<II")
STD_CONSTRAINT_HDR = struct.Struct("<BBBBIII16s")
CUSTOM_CONSTRAINT = struct.Struct("<II32s")
CONSTRAINT_PREPARE = struct.Struct("<IIQ")
STD_CONTROL_GATE_EDGE = struct.Struct("<BBBB")
STD_CONTROL_GATE_HDR = struct.Struct("<BBBBI")
_STD_SCORES_REQ = struct.Struct("<HBBI")
_STD_SCORES_RES_HDR = struct.Struct("<HBBI")
_STD_GEN_STATE = struct.Struct("<QIIQQII")
_STD_ARTIFACT_SPAN_HDR = struct.Struct("<II")
_STD_WRITE_RECEIPT_HDR = struct.Struct("<II")

assert _EXT_HDR.size == EXT_HDR_BYTES
assert _SLOT_REF.size == KEEL_SLOT_REF_BYTES
assert _ATTEMPT_ID.size == KEEL_ATTEMPT_ID_BYTES
assert _BUFFER_SLICE.size == KEEL_BUFFER_SLICE_BYTES
assert _GEN_SPEC_HDR.size == KEEL_GEN_SPEC_HDR_BYTES
assert _SCORE_TOKEN_HDR.size == KEEL_SCORE_TOKEN_HDR_BYTES
assert _TOKEN_SCORE_PAIR.size == KEEL_TOKEN_SCORE_PAIR_BYTES
assert _ARTIFACT_SPAN.size == KEEL_ARTIFACT_SPAN_BYTES
assert _SPAN_ENTRY.size == KEEL_SPAN_ENTRY_BYTES
assert _SNAPSHOT_REF.size == KEEL_SNAPSHOT_REF_BYTES
assert _SAVE_TARGET.size == KEEL_SAVE_TARGET_BYTES
assert _STEP_SUBMIT_HDR.size == KEEL_STEP_SUBMIT_HDR_BYTES
assert _SLOT_OP_HDR.size == KEEL_SLOT_OP_HDR_BYTES
assert _OP_ACQUIRE_HDR.size == KEEL_OP_ACQUIRE_HDR_BYTES
assert _OP_MAP_PAGES_HDR.size == KEEL_OP_MAP_PAGES_HDR_BYTES
assert _OP_RESTORE_HDR.size == KEEL_OP_RESTORE_HDR_BYTES
assert _OP_SAVE_HDR.size == KEEL_OP_SAVE_HDR_BYTES
assert _OP_RELEASE_HDR.size == KEEL_OP_RELEASE_HDR_BYTES
assert _STEP_HDR.size == KEEL_STEP_HDR_BYTES
assert _STEP_MEMBER.size == KEEL_STEP_MEMBER_BYTES
assert _STEP_DONE_HDR.size == KEEL_STEP_DONE_HDR_BYTES
assert _OP_STATUS.size == KEEL_OP_STATUS_BYTES
assert _WRITE_RECEIPT.size == KEEL_WRITE_RECEIPT_BYTES
assert _STEP_MEMBER_RESULT_HDR.size == KEEL_STEP_MEMBER_RESULT_HDR_BYTES
assert _CONTINUATION_HDR.size == KEEL_CONTINUATION_HDR_BYTES
assert _TRANSFER_RES_HDR.size == KEEL_TRANSFER_RES_HDR_BYTES
assert _REQ_START_HDR.size == KEEL_REQ_START_HDR_BYTES
assert _REQ_DECISION_HDR.size == KEEL_REQ_DECISION_HDR_BYTES
assert _REQ_CANCEL.size == KEEL_REQ_CANCEL_BYTES
assert _REQ_DELTA_HDR.size == KEEL_REQ_DELTA_HDR_BYTES
assert _CREDIT.size == KEEL_CREDIT_BYTES
assert _REQ_END_HDR.size == KEEL_REQ_END_HDR_BYTES
assert _ARTIFACT_KEY.size == KEEL_ARTIFACT_KEY_BYTES
assert _AUX_SUBMIT_HDR.size == KEEL_AUX_SUBMIT_HDR_BYTES
assert _AUX_ITEM_RESULT.size == KEEL_AUX_ITEM_RESULT_BYTES
assert _AUX_DONE_HDR.size == KEEL_AUX_DONE_HDR_BYTES
assert _TRANSFER_RANGE.size == KEEL_TRANSFER_RANGE_BYTES
assert _TRANSFER_CMD_HDR.size == KEEL_TRANSFER_CMD_HDR_BYTES
assert _TRANSFER_RESULT_HDR.size == KEEL_TRANSFER_RESULT_HDR_BYTES
assert _CACHE_SYNC_HDR.size == KEEL_CACHE_SYNC_HDR_BYTES
assert _CACHE_EVENT_HDR.size == KEEL_CACHE_EVENT_HDR_BYTES
assert _AUX_CANCEL.size == KEEL_AUX_CANCEL_BYTES
assert _PRESSURE_HDR.size == KEEL_PRESSURE_HDR_BYTES
assert _STD_PENALTIES.size == KEEL_STD_PENALTIES_BYTES
assert _STD_MIN_P.size == KEEL_STD_MIN_P_BYTES
assert _STD_TOKEN_FILTER_HDR.size == KEEL_STD_TOKEN_FILTER_HDR_BYTES
assert STD_CONSTRAINT_HDR.size == KEEL_STD_CONSTRAINT_HDR_BYTES
assert CUSTOM_CONSTRAINT.size == sc.KEEL_CUSTOM_CONSTRAINT_BYTES
assert STD_CONTROL_GATE_EDGE.size == KEEL_STD_CONTROL_GATE_EDGE_BYTES
assert STD_CONTROL_GATE_HDR.size == KEEL_STD_CONTROL_GATE_HDR_BYTES
assert _STD_SCORES_REQ.size == KEEL_STD_SCORES_REQ_BYTES
assert _STD_SCORES_RES_HDR.size == KEEL_STD_SCORES_RES_HDR_BYTES
assert _STD_GEN_STATE.size == KEEL_STD_GEN_STATE_BYTES
assert _STD_ARTIFACT_SPAN_HDR.size == KEEL_STD_ARTIFACT_SPAN_HDR_BYTES
assert _STD_WRITE_RECEIPT_HDR.size == KEEL_STD_WRITE_RECEIPT_HDR_BYTES

_ZERO_8 = b"\x00" * 8
_U32_MAX = 0xFFFF_FFFF
_U64_MAX = 0xFFFF_FFFF_FFFF_FFFF


# ---------------------------------------------------------------------------
# Unified Extension Envelope
# ---------------------------------------------------------------------------


class ExtError(ValueError):
    """Malformed or schema-violating extension record container."""


def ext_encoded_record_len(payload_len: int) -> int:
    return ((EXT_HDR_BYTES + payload_len) + (EXT_ALIGN - 1)) & ~(EXT_ALIGN - 1)


@dataclass(frozen=True, slots=True)
class ExtRecord:
    schema_id: int
    required: bool
    offset: int
    payload: bytes


class ExtWriter:
    def __init__(self, capacity: int = _U32_MAX) -> None:
        self._buf = bytearray()
        self._capacity = min(capacity, _U32_MAX)
        self._count = 0

    def push(self, schema_id: int, required: bool, payload: bytes | memoryview) -> int:
        if self._count >= 0xFFFF:
            raise ExtError("too many extension records")
        if schema_id <= 0 or schema_id > 0xFFFF:
            raise ExtError(f"schema_id must be in 1..65535, got {schema_id}")
        raw = bytes(payload)
        plen = len(raw)
        if plen > _U32_MAX:
            raise ExtError("payload exceeds u32")
        offset = len(self._buf)
        rec_len = ext_encoded_record_len(plen)
        if offset + rec_len > self._capacity:
            raise ExtError("extension container capacity exceeded")
        flags = EXT_FLAG_REQUIRED if required else 0
        self._buf.extend(_EXT_HDR.pack(schema_id, flags, plen))
        self._buf.extend(raw)
        pad = rec_len - EXT_HDR_BYTES - plen
        if pad:
            self._buf.extend(_ZERO_8[:pad])
        self._count += 1
        return offset

    def to_bytes(self) -> bytes:
        return bytes(self._buf)

    def __len__(self) -> int:
        return len(self._buf)


def iter_ext_records(buf: bytes | bytearray | memoryview) -> list[ExtRecord]:
    mv = memoryview(buf)
    n = len(mv)
    if n > _U32_MAX:
        raise ExtError("extension container exceeds u32")
    if n % EXT_ALIGN != 0:
        raise ExtError(f"ext container length {n} not 8-byte aligned")
    out: list[ExtRecord] = []
    pos = 0
    while pos < n:
        if len(out) >= 0xFFFF:
            raise ExtError("too many extension records")
        if n - pos < EXT_HDR_BYTES:
            raise ExtError(f"truncated ext header at {pos}")
        schema_id, flags, plen = _EXT_HDR.unpack_from(mv, pos)
        if schema_id == 0:
            raise ExtError(f"zero schema_id at {pos}")
        if flags & ~EXT_FLAG_REQUIRED:
            raise ExtError(f"unsupported ext flags {flags:#x} at {pos}")
        pstart = pos + EXT_HDR_BYTES
        pend = pstart + plen
        rec_end = pos + ext_encoded_record_len(plen)
        if pend > n or rec_end > n:
            raise ExtError(f"ext record at {pos} exceeds container bounds")
        for b in mv[pend:rec_end]:
            if b != 0:
                raise ExtError(f"non-zero ext padding at {pos}")
        out.append(
            ExtRecord(
                schema_id, bool(flags & EXT_FLAG_REQUIRED), pos, bytes(mv[pstart:pend])
            )
        )
        pos = rec_end
    return out


def validate_ext_container_framing(buf: bytes | bytearray | memoryview) -> None:
    iter_ext_records(buf)


def validate_disjoint_exhaustive_ranges(
    total_len: int, step_ext_bytes: int, member_ranges: list[tuple[int, int]]
) -> None:
    if total_len % EXT_ALIGN != 0 or step_ext_bytes % EXT_ALIGN != 0:
        raise ExtError("step/total ext lengths must be 8-byte aligned")
    if step_ext_bytes > total_len:
        raise ExtError("step_ext_bytes exceeds total_ext_bytes")
    intervals: list[tuple[int, int]] = []
    if step_ext_bytes > 0:
        intervals.append((0, step_ext_bytes))
    for off, length in member_ranges:
        if off % EXT_ALIGN != 0 or length % EXT_ALIGN != 0:
            raise ExtError("member ext_offset and ext_len must be 8-byte aligned")
        end = off + length
        if off < 0 or length < 0 or end > total_len:
            raise ExtError("member ext range out of bounds")
        if length > 0:
            if off < step_ext_bytes:
                raise ExtError("member ext range overlaps step_ext prefix")
            intervals.append((off, end))
    intervals.sort()
    cursor = 0
    for start, end in intervals:
        if start < cursor:
            raise ExtError("overlapping ext ranges")
        if start > cursor:
            raise ExtError("gap in ext ranges")
        cursor = end
    if cursor != total_len:
        raise ExtError("ext ranges do not cover total_ext_bytes")


# ---------------------------------------------------------------------------
# Dataclasses for All 16 Ring Message Families
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SlotRef:
    slot: int
    generation: int


@dataclass(frozen=True, slots=True)
class AttemptId:
    request_id: int
    dispatch_gen: int
    output_epoch: int
    replica_incarnation: int
    role_gen: int


@dataclass(frozen=True, slots=True)
class BufferSlice:
    buffer_id: int
    generation: int
    offset: int
    byte_len: int


@dataclass(frozen=True, slots=True)
class ArtifactSpan:
    artifact_id: bytes
    token_offset: int
    token_len: int
    row_offset: int
    row_len: int


@dataclass(frozen=True, slots=True)
class SpanEntry:
    offset: int
    capacity: int
    len: int

    def valid(self) -> bool:
        return (
            self.capacity > 0
            and 0 <= self.len <= self.capacity
            and self.offset + self.capacity <= _U64_MAX
        )


@dataclass(frozen=True, slots=True)
class SnapshotRef:
    kind: int
    storage_mode: StorageMode
    flags: int
    region_id: int
    region_gen: int
    offset: int
    byte_len: int


@dataclass(frozen=True, slots=True)
class SaveTarget:
    kind: int
    storage_mode: StorageMode
    flags: int
    region_id: int
    region_gen: int
    offset: int
    capacity: int


@dataclass(frozen=True, slots=True)
class ScoreEntry:
    chosen_logprob: float
    top_scores: list[tuple[int, float]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class GenerationSpec:
    prompt_len: int
    seed: int
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    eos_token_ids: list[int] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class Continuation:
    attempt: AttemptId
    prompt_len: int
    generated_g: int
    cursor_c: int
    protected_r: int
    original_budget: int
    pending_token: int | None
    pending_logprob: float | None
    seed: int
    rng_algo: str
    rng_state: int
    policy_digest: bytes
    lookback_includes_pending: bool
    snapshots: list[SnapshotRef] = field(default_factory=list)
    history_tokens: list[int] | None = None
    history_slice: BufferSlice | None = None
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class AcquireOp:
    slot_ref: SlotRef
    stream_id: int
    attempt: AttemptId
    role: ExecutionRole
    flags: int
    spec: GenerationSpec


@dataclass(frozen=True, slots=True)
class MapPagesOp:
    slot_ref: SlotRef
    kind: int
    region_id: int
    region_gen: int
    first_page: int
    access: AccessRights
    storage_mode: StorageMode
    pages: list[int] = field(default_factory=list)
    spans: list[SpanEntry] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RestoreOp:
    slot_ref: SlotRef
    prompt_len: int
    cursor_c: int
    protected_r: int
    generated_g: int
    original_budget: int
    rng_seed: int
    rng_state: int
    pending_token: int | None = None
    pending_logprob: float | None = None
    drop_stale_mappings: bool = False
    handoff: bool = False
    snapshots: list[SnapshotRef] = field(default_factory=list)
    history_tokens: list[int] = field(default_factory=list)
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class SaveOp:
    slot_ref: SlotRef
    position: int
    handoff: bool
    targets: list[SaveTarget] = field(default_factory=list)
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class ReleaseOp:
    slot_ref: SlotRef
    flags: int = 0


SlotOp = AcquireOp | MapPagesOp | RestoreOp | SaveOp | ReleaseOp


@dataclass(frozen=True, slots=True)
class ChainedInput:
    producer_slot_ref: SlotRef
    producer_ticket: int
    result_kind: ChainResultKind


@dataclass(frozen=True, slots=True)
class StepMember:
    slot_ref: SlotRef
    action: StepAction
    input_source: InputSource
    chained: ChainedInput | None
    spec_width: int
    max_output: int
    position: int
    protected_prefix_end: int
    flags: int
    tokens_offset: int
    tokens_len: int
    ext_offset: int
    ext_len: int


@dataclass(frozen=True, slots=True)
class StepBatch:
    shape: StepShape
    physical_row_budget: int
    verify_width: int | None
    members: list[StepMember]
    tokens: list[int]
    step_ext_bytes: int
    ext: bytes

    def validate_width(self, support: dict | str | None = None) -> None:
        """Check wire bounds and, when provided, the negotiated speculation mode."""
        width = self.verify_width
        if width is None:
            return
        shape = self.shape
        uniform = False
        if support is not None:
            split = (
                support.get("split_draft_verify") if isinstance(support, dict) else None
            )
            if not split or shape.spec_width > split["max_width"]:
                raise ValueError("verify width requires negotiated split speculation")
            uniform = split["uniform_width"]
        if (
            type(width) is not int
            or not 2 <= width <= 0xFFFF
            or shape.mode != ExecMode.SPEC_VERIFY
            or width - 1 > shape.spec_width
            or any(
                m.action != StepAction.VERIFY
                or not width - 1 <= m.spec_width <= shape.spec_width
                or (uniform and m.spec_width != shape.spec_width)
                for m in self.members
            )
        ):
            raise ValueError("invalid verify width")


@dataclass(frozen=True, slots=True)
class StepSubmit:
    ticket: int
    ops: list[SlotOp] = field(default_factory=list)
    step: StepBatch | None = None
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class OpStatus:
    op_index: int
    slot_ref: SlotRef
    status: OpStatusKind
    fault_code: int = 0


@dataclass(frozen=True, slots=True)
class WriteReceipt:
    op_index: int
    slot_ref: SlotRef
    target_index: int
    kind: int
    written_bytes: int


@dataclass(frozen=True, slots=True)
class StepMemberResult:
    slot_ref: SlotRef
    committed_pos: int
    accepted_proposals: int
    finish_reason: FinishReason | None
    status: MemberStatus
    fault_code: int
    tokens: list[int] = field(default_factory=list)
    scores: list[ScoreEntry] = field(default_factory=list)
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class StepDone:
    ticket: int
    flags: int = 0
    op_statuses: list[OpStatus] = field(default_factory=list)
    writes: list[WriteReceipt] = field(default_factory=list)
    results: list[StepMemberResult] = field(default_factory=list)
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class TransferReservation:
    transfer_id: int
    grant_id: int
    grant_gen: int
    flags: int
    handle: bytes


@dataclass(frozen=True, slots=True)
class RequestStart:
    stream_id: int
    attempt: AttemptId
    role: ExecutionRole
    adapter_id: str
    cache_scope: str
    inline_tokens: list[int] | None
    token_slice: BufferSlice | None
    artifact_spans: list[ArtifactSpan]
    spec: GenerationSpec
    continuation: Continuation | None
    transfer_reservation: TransferReservation | None
    priority: int
    remaining_budget_ms: int
    initial_credit_tokens: int
    initial_credit_bytes: int
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class RequestDecision:
    stream_id: int
    accepted: bool
    failure: StructuredFailure | None = None
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class RequestCancel:
    stream_id: int
    reason: CancelReason


@dataclass(frozen=True, slots=True)
class RequestDelta:
    stream_id: int
    sequence: int
    prompt_progress: int
    first_index: int
    tokens: list[int]
    scores: list[ScoreEntry] = field(default_factory=list)
    cached_tokens: int | None = None
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class Credit:
    stream_id: int
    cumulative_tokens: int
    cumulative_bytes: int


@dataclass(frozen=True, slots=True)
class RequestUsage:
    prompt_tokens: int
    generated_tokens: int
    cached_tokens: int | None = None
    replayed_tokens: int | None = None


@dataclass(frozen=True, slots=True)
class RequestEnd:
    stream_id: int
    next_sequence: int
    final_count: int
    outcome: RequestOutcome
    usage: RequestUsage
    failure: StructuredFailure | None = None
    cut: Continuation | None = None
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class ArtifactKey:
    artifact_id: bytes
    content_digest: bytes
    scope_digest: bytes
    encoder_digest: bytes


@dataclass(frozen=True, slots=True)
class AuxSubmit:
    ticket: int
    task_schema_id: int
    flags: int
    input_slices: list[BufferSlice]
    output_grants: list[BufferSlice]
    artifact_keys: list[ArtifactKey]
    dependencies: list[int]
    metadata: bytes
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class AuxItemResult:
    artifact_id: bytes
    status: AuxItemStatus
    flags: int
    fault_code: int
    valid_offset: int
    valid_bytes: int


@dataclass(frozen=True, slots=True)
class AuxDone:
    ticket: int
    readers_released: bool
    items: list[AuxItemResult] = field(default_factory=list)
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class TransferRange:
    kind: int
    part_id: int
    src_rank: int
    dst_rank: int
    src_region_gen: int
    dst_region_gen: int
    logical_start: int
    logical_len: int
    byte_offset: int
    byte_len: int


@dataclass(frozen=True, slots=True)
class TransferCommand:
    ticket: int
    transfer_id: int
    op: TransferOp
    has_manifest: bool
    src_grant_gen: int
    dst_grant_gen: int
    flags: int
    manifest_digest: bytes
    stream_id: int
    ranges: list[TransferRange] = field(default_factory=list)
    opaque_handle: bytes = b""
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class TransferResult:
    ticket: int
    transfer_id: int
    op: TransferOp
    status: TransferStatus
    grant_gen: int
    manifest_digest: bytes
    bytes_transferred: int
    opaque_handle: bytes = b""
    failure: StructuredFailure | None = None
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class CacheSync:
    feed_incarnation: int
    after_sequence: int
    op: CacheSyncOp
    scope: str
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class CacheEvent:
    feed_incarnation: int
    sequence: int
    kind: CacheEventKind
    medium: CacheMedium
    gap_reset: bool
    group_id: int
    depth: int
    parent_key: bytes | None
    scope: str
    key_space: str
    block_keys: list[bytes] = field(default_factory=list)
    ext: bytes = b""


@dataclass(frozen=True, slots=True)
class AuxCancel:
    ticket: int
    reason: CancelReason


@dataclass(frozen=True, slots=True)
class PressureSample:
    incarnation: int
    sequence: int
    interval_ms: int
    active_requests: int
    queued_requests: int
    throttle_state: ThrottleState
    queued_tokens: int
    active_tokens: int
    free_blocks: int | None = None
    free_bytes: int | None = None
    ext: bytes = b""


# ---------------------------------------------------------------------------
# Pure Python Binary Cursor & Helpers
# ---------------------------------------------------------------------------


class _Cursor:
    __slots__ = ("mv", "pos", "n")

    def __init__(self, buf: bytes | bytearray | memoryview) -> None:
        self.mv = memoryview(buf)
        self.pos = 0
        self.n = len(self.mv)

    def take(self, k: int) -> memoryview:
        if k < 0 or self.pos + k > self.n:
            raise ValueError("truncated binary record")
        s = self.mv[self.pos : self.pos + k]
        self.pos += k
        return s

    def unpack(self, st: struct.Struct) -> tuple[Any, ...]:
        end = self.pos + st.size
        if end > self.n:
            raise ValueError("truncated binary record")
        vals = st.unpack_from(self.mv, self.pos)
        self.pos = end
        return vals

    def expect_zero(self, k: int) -> None:
        s = self.take(k)
        for b in s:
            if b != 0:
                raise ValueError("non-zero reserved or padding bytes")

    def align_pad8(self, unaligned_len: int) -> None:
        rem = unaligned_len & 7
        if rem:
            self.expect_zero(8 - rem)

    def take_u32_list(self, count: int) -> list[int]:
        raw = self.take(count * 4)
        if count == 0:
            return []
        return list(struct.unpack(f"<{count}I", raw))

    def take_u64_list(self, count: int) -> list[int]:
        raw = self.take(count * 8)
        if count == 0:
            return []
        return list(struct.unpack(f"<{count}Q", raw))

    def take_padded_bytes(self, length: int) -> bytes:
        b = bytes(self.take(length))
        self.align_pad8(length)
        return b

    def take_padded_str(self, length: int) -> str:
        raw = bytes(self.take(length))
        s = raw.decode("utf-8")
        self.align_pad8(length)
        return s

    def take_ext(self, ext_bytes: int) -> bytes:
        if ext_bytes % 8 != 0:
            raise ValueError("ext_bytes must be 8-byte aligned")
        raw = bytes(self.take(ext_bytes))
        validate_ext_container_framing(raw)
        return raw

    def finish_exact(self) -> None:
        if self.pos != self.n:
            raise ValueError("unexpected trailing bytes")

    def finish_padded(self) -> None:
        rem = self.n - self.pos
        if rem >= 8:
            raise ValueError("unexpected trailing bytes")
        for b in self.mv[self.pos :]:
            if b != 0:
                raise ValueError("non-zero ring padding")


def _pad8(buf: bytearray, unaligned_len: int) -> None:
    rem = unaligned_len & 7
    if rem:
        buf.extend(_ZERO_8[: 8 - rem])


def _pack_u32_list(buf: bytearray, vals: list[int]) -> None:
    if vals:
        buf.extend(struct.pack(f"<{len(vals)}I", *vals))


def _check_finite(v: float, name: str) -> None:
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite")


def _validate_gen_spec(spec: GenerationSpec) -> None:
    if spec.prompt_len <= 0:
        raise ValueError("GenerationSpec prompt_len must be positive")
    _check_finite(spec.temperature, "temperature")
    if spec.temperature < 0.0:
        raise ValueError("GenerationSpec temperature must be >= 0")
    _check_finite(spec.top_p, "top_p")
    if spec.top_p <= 0.0 or spec.top_p > 1.0:
        raise ValueError("GenerationSpec top_p must be in (0, 1]")
    if spec.top_k < -1 or spec.top_k == 0:
        raise ValueError("GenerationSpec top_k must be -1 or positive")
    if len(set(spec.eos_token_ids)) != len(spec.eos_token_ids):
        raise ValueError("GenerationSpec duplicate eos_token_id")
    if len(set(spec.stop_token_ids)) != len(spec.stop_token_ids):
        raise ValueError("GenerationSpec duplicate stop_token_id")
    validate_ext_container_framing(spec.ext)


def _encode_gen_spec(buf: bytearray, spec: GenerationSpec) -> None:
    _validate_gen_spec(spec)
    buf.extend(
        _GEN_SPEC_HDR.pack(
            spec.prompt_len,
            spec.seed,
            spec.max_new_tokens,
            spec.temperature,
            spec.top_p,
            spec.top_k,
            len(spec.eos_token_ids),
            len(spec.stop_token_ids),
            len(spec.ext),
            0,
        )
    )
    _pack_u32_list(buf, spec.eos_token_ids)
    _pack_u32_list(buf, spec.stop_token_ids)
    _pad8(buf, (len(spec.eos_token_ids) + len(spec.stop_token_ids)) * 4)
    buf.extend(spec.ext)


def _decode_gen_spec(cur: _Cursor) -> GenerationSpec:
    (
        prompt_len,
        seed,
        max_new_tokens,
        temperature,
        top_p,
        top_k,
        eos_count,
        stop_count,
        ext_bytes,
        reserved,
    ) = cur.unpack(_GEN_SPEC_HDR)
    if reserved != 0:
        raise ValueError("GenerationSpec non-zero reserved")
    eos_ids = cur.take_u32_list(eos_count)
    stop_ids = cur.take_u32_list(stop_count)
    cur.align_pad8((eos_count + stop_count) * 4)
    ext = cur.take_ext(ext_bytes)
    spec = GenerationSpec(
        prompt_len=prompt_len,
        seed=seed,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        eos_token_ids=eos_ids,
        stop_token_ids=stop_ids,
        ext=ext,
    )
    _validate_gen_spec(spec)
    return spec


def _encode_scores(buf: bytearray, scores: list[ScoreEntry]) -> None:
    for entry in scores:
        _check_finite(entry.chosen_logprob, "chosen_logprob")
        buf.extend(
            _SCORE_TOKEN_HDR.pack(entry.chosen_logprob, len(entry.top_scores), 0)
        )
        for tok, lp in entry.top_scores:
            _check_finite(lp, "top_score")
            buf.extend(_TOKEN_SCORE_PAIR.pack(tok, lp))


def _decode_scores(cur: _Cursor, count: int) -> list[ScoreEntry]:
    out: list[ScoreEntry] = []
    for _ in range(count):
        chosen_lp, tc, res = cur.unpack(_SCORE_TOKEN_HDR)
        if res != 0:
            raise ValueError("ScoreEntry non-zero reserved")
        _check_finite(chosen_lp, "chosen_logprob")
        tops: list[tuple[int, float]] = []
        for _ in range(tc):
            tok, lp = cur.unpack(_TOKEN_SCORE_PAIR)
            _check_finite(lp, "top_score")
            tops.append((tok, lp))
        out.append(ScoreEntry(chosen_lp, tops))
    return out


def _validate_snapshot_ref(s: SnapshotRef) -> None:
    if s.region_gen <= 0:
        raise ValueError("SnapshotRef region_gen must be non-zero")
    if s.storage_mode == StorageMode.FIXED_PAGES:
        if s.byte_len != 0 or s.offset > _U32_MAX:
            raise ValueError(
                "FixedPages SnapshotRef requires byte_len == 0 and u32 offset"
            )
    else:
        if s.byte_len == 0 or s.offset + s.byte_len > _U64_MAX:
            raise ValueError("ByteArenaSpans SnapshotRef invalid span")


def _encode_snapshot_ref(buf: bytearray, s: SnapshotRef) -> None:
    _validate_snapshot_ref(s)
    buf.extend(
        _SNAPSHOT_REF.pack(
            s.kind,
            int(s.storage_mode),
            s.flags,
            s.region_id,
            s.region_gen,
            0,
            s.offset,
            s.byte_len,
        )
    )


def _decode_snapshot_ref(cur: _Cursor) -> SnapshotRef:
    kind, sm, flags, rid, rgen, res, off, blen = cur.unpack(_SNAPSHOT_REF)
    if res != 0:
        raise ValueError("SnapshotRef non-zero reserved")
    s = SnapshotRef(kind, StorageMode(sm), flags, rid, rgen, off, blen)
    _validate_snapshot_ref(s)
    return s


def _validate_save_target(t: SaveTarget) -> None:
    if t.region_gen <= 0:
        raise ValueError("SaveTarget region_gen must be non-zero")
    if t.storage_mode == StorageMode.FIXED_PAGES:
        if t.capacity != 0 or t.offset > _U32_MAX:
            raise ValueError(
                "FixedPages SaveTarget requires capacity == 0 and u32 offset"
            )
    else:
        if t.capacity == 0 or t.offset + t.capacity > _U64_MAX:
            raise ValueError("ByteArenaSpans SaveTarget invalid capacity")


def _encode_save_target(buf: bytearray, t: SaveTarget) -> None:
    _validate_save_target(t)
    buf.extend(
        _SAVE_TARGET.pack(
            t.kind,
            int(t.storage_mode),
            t.flags,
            t.region_id,
            t.region_gen,
            0,
            t.offset,
            t.capacity,
        )
    )


def _decode_save_target(cur: _Cursor) -> SaveTarget:
    kind, sm, flags, rid, rgen, res, off, cap = cur.unpack(_SAVE_TARGET)
    if res != 0:
        raise ValueError("SaveTarget non-zero reserved")
    t = SaveTarget(kind, StorageMode(sm), flags, rid, rgen, off, cap)
    _validate_save_target(t)
    return t


def _validate_write_receipts(
    writes: list[WriteReceipt], op_statuses: list[OpStatus]
) -> None:
    if not writes:
        return
    failed = {s.op_index for s in op_statuses if s.status != OpStatusKind.OK}
    prev: tuple[int, int, int, int, int] | None = None
    for w in writes:
        if w.written_bytes <= 0:
            raise ValueError("WriteReceipt written_bytes must be positive")
        if w.op_index in failed:
            raise ValueError("WriteReceipt reported for failed/skipped op")
        page_kind_cand = _U32_MAX - w.op_index
        if page_kind_cand <= 0xFFFF and w.kind != page_kind_cand:
            raise ValueError("page WriteReceipt kind mismatch")
        key = (
            w.op_index,
            w.slot_ref.slot,
            w.slot_ref.generation,
            w.target_index,
            w.kind,
        )
        if prev is not None and prev >= key:
            raise ValueError("duplicate or unordered WriteReceipt")
        prev = key


def encode_continuation(c: Continuation) -> bytes:
    if c.prompt_len <= 0 or c.generated_g > c.original_budget:
        raise ValueError("Continuation invalid prompt_len or generated_g")
    if len(c.policy_digest) != 32:
        raise ValueError("Continuation policy_digest must be 32 bytes")
    validate_ext_container_framing(c.ext)
    lo = c.attempt.request_id & _U64_MAX
    hi = (c.attempt.request_id >> 64) & _U64_MAX
    flags = 0
    if c.pending_token is not None:
        flags |= CONTINUATION_FLAGS_HAS_PENDING_TOKEN
    if c.pending_logprob is not None:
        if c.pending_token is None:
            raise ValueError("Continuation pending_logprob requires pending_token")
        _check_finite(c.pending_logprob, "pending_logprob")
        flags |= CONTINUATION_FLAGS_HAS_PENDING_SCORE
    if c.lookback_includes_pending:
        flags |= CONTINUATION_FLAGS_LOOKBACK_INCLUDES_PENDING
    if c.history_slice is not None:
        flags |= CONTINUATION_FLAGS_HISTORY_IN_SLICE
        hist_count = 0
    else:
        hist_count = len(c.history_tokens or [])
    algo_b = c.rng_algo.encode("utf-8")
    buf = bytearray()
    buf.extend(
        _CONTINUATION_HDR.pack(
            lo,
            hi,
            c.attempt.dispatch_gen,
            c.attempt.output_epoch,
            c.attempt.replica_incarnation,
            c.attempt.role_gen,
            c.prompt_len,
            c.cursor_c,
            c.protected_r,
            c.seed,
            c.rng_state,
            c.policy_digest,
            c.generated_g,
            c.original_budget,
            c.pending_token or 0,
            c.pending_logprob or 0.0,
            flags,
            len(algo_b),
            len(c.snapshots),
            hist_count,
            len(c.ext),
            0,
        )
    )
    buf.extend(algo_b)
    _pad8(buf, len(algo_b))
    for s in c.snapshots:
        _encode_snapshot_ref(buf, s)
    if c.history_slice is not None:
        if c.history_slice.generation <= 0:
            raise ValueError("BufferSlice generation must be non-zero")
        buf.extend(
            _BUFFER_SLICE.pack(
                c.history_slice.buffer_id,
                c.history_slice.generation,
                c.history_slice.offset,
                c.history_slice.byte_len,
            )
        )
    else:
        toks = c.history_tokens or []
        _pack_u32_list(buf, toks)
        _pad8(buf, len(toks) * 4)
    buf.extend(c.ext)
    return bytes(buf)


def decode_continuation(buf: bytes | bytearray | memoryview) -> Continuation:
    cur = _Cursor(buf)
    (
        lo,
        hi,
        dgen,
        oep,
        rinc,
        rgen,
        prompt_len,
        cursor_c,
        protected_r,
        seed,
        rng_state,
        policy_digest,
        gen_g,
        orig_budget,
        ptok_raw,
        plp_raw,
        flags,
        algo_len,
        snap_count,
        hist_count,
        ext_bytes,
        reserved,
    ) = cur.unpack(_CONTINUATION_HDR)
    if reserved != 0:
        raise ValueError("Continuation non-zero reserved")
    allowed = (
        CONTINUATION_FLAGS_HAS_PENDING_TOKEN
        | CONTINUATION_FLAGS_HAS_PENDING_SCORE
        | CONTINUATION_FLAGS_LOOKBACK_INCLUDES_PENDING
        | CONTINUATION_FLAGS_HISTORY_IN_SLICE
    )
    if flags & ~allowed:
        raise ValueError("Continuation invalid flags")
    algo = cur.take_padded_str(algo_len)
    snaps = [_decode_snapshot_ref(cur) for _ in range(snap_count)]
    if flags & CONTINUATION_FLAGS_HISTORY_IN_SLICE:
        if hist_count != 0:
            raise ValueError(
                "Continuation HISTORY_IN_SLICE requires history_count == 0"
            )
        bid, bgen, boff, blen = cur.unpack(_BUFFER_SLICE)
        if bgen == 0:
            raise ValueError("BufferSlice generation must be non-zero")
        hist_toks = None
        hist_slice = BufferSlice(bid, bgen, boff, blen)
    else:
        hist_toks = cur.take_u32_list(hist_count)
        cur.align_pad8(hist_count * 4)
        hist_slice = None
    ext = cur.take_ext(ext_bytes)
    cur.finish_exact()
    ptok = ptok_raw if (flags & CONTINUATION_FLAGS_HAS_PENDING_TOKEN) else None
    if ptok is None and ptok_raw != 0:
        raise ValueError("Continuation non-zero pending_token without flag")
    plp = plp_raw if (flags & CONTINUATION_FLAGS_HAS_PENDING_SCORE) else None
    if plp is not None:
        if ptok is None:
            raise ValueError("Continuation pending_logprob without pending_token")
        _check_finite(plp, "pending_logprob")
    elif plp_raw != 0.0:
        raise ValueError("Continuation non-zero pending_logprob without flag")
    return Continuation(
        attempt=AttemptId((hi << 64) | lo, dgen, oep, rinc, rgen),
        prompt_len=prompt_len,
        generated_g=gen_g,
        cursor_c=cursor_c,
        protected_r=protected_r,
        original_budget=orig_budget,
        pending_token=ptok,
        pending_logprob=plp,
        seed=seed,
        rng_algo=algo,
        rng_state=rng_state,
        policy_digest=policy_digest,
        lookback_includes_pending=bool(
            flags & CONTINUATION_FLAGS_LOOKBACK_INCLUDES_PENDING
        ),
        snapshots=snaps,
        history_tokens=hist_toks,
        history_slice=hist_slice,
        ext=ext,
    )


# ---------------------------------------------------------------------------
# Pure Python Encoders & Decoders for All 16 Message Families
# ---------------------------------------------------------------------------


def encode_step_submit(submit: StepSubmit) -> bytes:
    if submit.ticket <= 0:
        raise ValueError("StepSubmit ticket must be non-zero")
    if not submit.ops and submit.step is None:
        raise ValueError("StepSubmit requires ops or step")
    validate_ext_container_framing(submit.ext)

    out = bytearray()
    out.extend(
        _STEP_SUBMIT_HDR.pack(
            submit.ticket,
            len(submit.ops),
            1 if submit.step is not None else 0,
            len(submit.ext),
            0,
        )
    )
    for op in submit.ops:
        pbuf = bytearray()
        if isinstance(op, AcquireOp):
            if op.stream_id <= 0:
                raise ValueError("Acquire stream_id must be non-zero")
            lo = op.attempt.request_id & _U64_MAX
            hi = (op.attempt.request_id >> 64) & _U64_MAX
            pbuf.extend(
                _OP_ACQUIRE_HDR.pack(
                    op.stream_id,
                    lo,
                    hi,
                    op.attempt.dispatch_gen,
                    op.attempt.output_epoch,
                    op.attempt.replica_incarnation,
                    op.attempt.role_gen,
                    int(op.role),
                    op.flags,
                    0,
                    0,
                )
            )
            _encode_gen_spec(pbuf, op.spec)
            tag = SLOT_OP_ACQUIRE
        elif isinstance(op, MapPagesOp):
            if op.region_gen <= 0 or not op.access.is_valid():
                raise ValueError("MapPages invalid region_gen or access")
            if op.storage_mode == StorageMode.FIXED_PAGES:
                count = len(op.pages)
                if count == 0:
                    raise ValueError("MapPages empty pages")
            else:
                count = len(op.spans)
                if count == 0 or any(not s.valid() for s in op.spans):
                    raise ValueError("MapPages invalid spans")
            pbuf.extend(
                _OP_MAP_PAGES_HDR.pack(
                    op.kind,
                    int(op.storage_mode),
                    op.access.to_wire(),
                    op.region_id,
                    op.region_gen,
                    op.first_page,
                    count,
                    0,
                )
            )
            if op.storage_mode == StorageMode.FIXED_PAGES:
                _pack_u32_list(pbuf, op.pages)
                _pad8(pbuf, count * 4)
            else:
                for sp in op.spans:
                    pbuf.extend(_SPAN_ENTRY.pack(sp.offset, sp.capacity, sp.len))
            tag = SLOT_OP_MAP_PAGES
        elif isinstance(op, RestoreOp):
            validate_ext_container_framing(op.ext)
            rflags = 0
            if op.pending_token is not None:
                rflags |= RESTORE_FLAGS_HAS_PENDING_TOKEN
            if op.pending_logprob is not None:
                if op.pending_token is None:
                    raise ValueError("Restore pending_logprob requires pending_token")
                _check_finite(op.pending_logprob, "pending_logprob")
                rflags |= RESTORE_FLAGS_HAS_PENDING_SCORE
            if op.drop_stale_mappings:
                rflags |= RESTORE_FLAGS_DROP_STALE_MAPPINGS
            if op.handoff:
                rflags |= RESTORE_FLAGS_HANDOFF
            pbuf.extend(
                _OP_RESTORE_HDR.pack(
                    op.prompt_len,
                    op.cursor_c,
                    op.protected_r,
                    op.rng_seed,
                    op.rng_state,
                    op.generated_g,
                    op.original_budget,
                    op.pending_token or 0,
                    op.pending_logprob or 0.0,
                    rflags,
                    len(op.snapshots),
                    len(op.history_tokens),
                    len(op.ext),
                )
            )
            for s in op.snapshots:
                _encode_snapshot_ref(pbuf, s)
            _pack_u32_list(pbuf, op.history_tokens)
            _pad8(pbuf, len(op.history_tokens) * 4)
            pbuf.extend(op.ext)
            tag = SLOT_OP_RESTORE
        elif isinstance(op, SaveOp):
            if not op.targets:
                raise ValueError("Save requires targets")
            validate_ext_container_framing(op.ext)
            sflags = SAVE_FLAGS_HANDOFF if op.handoff else 0
            pbuf.extend(
                _OP_SAVE_HDR.pack(op.position, sflags, len(op.targets), len(op.ext), 0)
            )
            for t in op.targets:
                _encode_save_target(pbuf, t)
            pbuf.extend(op.ext)
            tag = SLOT_OP_SAVE
        elif isinstance(op, ReleaseOp):
            pbuf.extend(_OP_RELEASE_HDR.pack(op.flags, 0))
            tag = SLOT_OP_RELEASE
        else:
            raise TypeError(f"unknown SlotOp: {type(op)}")
        out.extend(
            _SLOT_OP_HDR.pack(
                tag, 0, len(pbuf), op.slot_ref.slot, op.slot_ref.generation
            )
        )
        out.extend(pbuf)

    if submit.step is not None:
        st = submit.step
        if not st.members or len(st.members) != st.shape.member_count:
            raise ValueError("StepBatch member_count mismatch")
        st.validate_width()
        validate_ext_container_framing(st.ext)
        seen_slots: set[SlotRef] = set()
        ranges: list[tuple[int, int]] = []
        for m in st.members:
            if m.slot_ref in seen_slots:
                raise ValueError("duplicate slot_ref in StepBatch")
            seen_slots.add(m.slot_ref)
            if m.tokens_offset + m.tokens_len > len(st.tokens):
                raise ValueError("member token slice out of bounds")
            ranges.append((m.ext_offset, m.ext_len))
        validate_disjoint_exhaustive_ranges(len(st.ext), st.step_ext_bytes, ranges)
        validate_ext_container_framing(st.ext[: st.step_ext_bytes])
        for off, length in ranges:
            validate_ext_container_framing(st.ext[off : off + length])
        out.extend(
            _STEP_HDR.pack(
                int(st.shape.mode),
                st.shape.spec_width,
                st.shape.member_count,
                st.shape.token_rows,
                st.shape.variant,
                st.shape.context_class,
                st.physical_row_budget,
                int(st.verify_width is not None),
                st.verify_width or 0,
                len(st.tokens),
                st.step_ext_bytes,
                len(st.ext),
                0,
            )
        )
        for m in st.members:
            if m.chained is not None:
                ck = int(m.chained.result_kind)
                pt = m.chained.producer_ticket
                ps = m.chained.producer_slot_ref
            else:
                ck = int(ChainResultKind.NONE)
                pt = 0
                ps = SlotRef(0, 0)
            out.extend(
                _STEP_MEMBER.pack(
                    m.slot_ref.slot,
                    m.slot_ref.generation,
                    int(m.action),
                    int(m.input_source),
                    ck,
                    0,
                    m.spec_width,
                    m.max_output,
                    m.position,
                    m.protected_prefix_end,
                    pt,
                    ps.slot,
                    ps.generation,
                    m.flags,
                    m.tokens_offset,
                    m.tokens_len,
                    m.ext_offset,
                    m.ext_len,
                    0,
                )
            )
        _pack_u32_list(out, st.tokens)
        _pad8(out, len(st.tokens) * 4)
        out.extend(st.ext)

    out.extend(submit.ext)
    return bytes(out)


def decode_step_submit(buf: bytes | bytearray | memoryview) -> StepSubmit:
    cur = _Cursor(buf)
    ticket, op_count, has_step, ext_bytes, res = cur.unpack(_STEP_SUBMIT_HDR)
    if res != 0 or ticket == 0 or has_step > 1 or (op_count == 0 and has_step == 0):
        raise ValueError("invalid StepSubmit header")

    ops: list[SlotOp] = []
    for _ in range(op_count):
        op_tag, op_flags, plen, s_slot, s_gen = cur.unpack(_SLOT_OP_HDR)
        if op_flags != 0 or plen % 8 != 0:
            raise ValueError("invalid SlotOp header")
        sref = SlotRef(s_slot, s_gen)
        ocur = _Cursor(cur.take(plen))
        if op_tag == SLOT_OP_ACQUIRE:
            sid, lo, hi, dgen, oep, rinc, rgen, role_w, aflags, r0, r1 = ocur.unpack(
                _OP_ACQUIRE_HDR
            )
            if sid == 0 or r0 != 0 or r1 != 0:
                raise ValueError("invalid Acquire header")
            spec = _decode_gen_spec(ocur)
            ocur.finish_exact()
            ops.append(
                AcquireOp(
                    sref,
                    sid,
                    AttemptId((hi << 64) | lo, dgen, oep, rinc, rgen),
                    ExecutionRole(role_w),
                    aflags,
                    spec,
                )
            )
        elif op_tag == SLOT_OP_MAP_PAGES:
            kind, sm_w, acc_w, rid, rgen, fpage, count, r0 = ocur.unpack(
                _OP_MAP_PAGES_HDR
            )
            if r0 != 0 or rgen == 0 or count == 0:
                raise ValueError("invalid MapPages header")
            sm = StorageMode(sm_w)
            acc = AccessRights.from_wire(acc_w)
            if sm == StorageMode.FIXED_PAGES:
                pages = ocur.take_u32_list(count)
                ocur.align_pad8(count * 4)
                spans: list[SpanEntry] = []
            else:
                pages = []
                spans = []
                for _ in range(count):
                    sp = SpanEntry(*ocur.unpack(_SPAN_ENTRY))
                    if not sp.valid():
                        raise ValueError("invalid SpanEntry")
                    spans.append(sp)
            ocur.finish_exact()
            ops.append(MapPagesOp(sref, kind, rid, rgen, fpage, acc, sm, pages, spans))
        elif op_tag == SLOT_OP_RESTORE:
            (
                plen_tok,
                cc,
                pr,
                rseed,
                rstate,
                gg,
                obud,
                ptok_raw,
                plp_raw,
                rflags,
                scount,
                hcount,
                rext_len,
            ) = ocur.unpack(_OP_RESTORE_HDR)
            if plen_tok == 0 or gg > obud:
                raise ValueError("invalid Restore counters")
            allowed_r = (
                RESTORE_FLAGS_HAS_PENDING_TOKEN
                | RESTORE_FLAGS_HAS_PENDING_SCORE
                | RESTORE_FLAGS_DROP_STALE_MAPPINGS
                | RESTORE_FLAGS_HANDOFF
            )
            if rflags & ~allowed_r:
                raise ValueError("invalid Restore flags")
            snaps = [_decode_snapshot_ref(ocur) for _ in range(scount)]
            htoks = ocur.take_u32_list(hcount)
            ocur.align_pad8(hcount * 4)
            rext = ocur.take_ext(rext_len)
            ocur.finish_exact()
            ptok = ptok_raw if (rflags & RESTORE_FLAGS_HAS_PENDING_TOKEN) else None
            if ptok is None and ptok_raw != 0:
                raise ValueError("Restore non-zero pending_token without flag")
            plp = plp_raw if (rflags & RESTORE_FLAGS_HAS_PENDING_SCORE) else None
            if plp is not None:
                if ptok is None:
                    raise ValueError("Restore pending_logprob without pending_token")
                _check_finite(plp, "pending_logprob")
            elif plp_raw != 0.0:
                raise ValueError("Restore non-zero pending_logprob without flag")
            ops.append(
                RestoreOp(
                    sref,
                    plen_tok,
                    cc,
                    pr,
                    gg,
                    obud,
                    rseed,
                    rstate,
                    ptok,
                    plp,
                    bool(rflags & RESTORE_FLAGS_DROP_STALE_MAPPINGS),
                    bool(rflags & RESTORE_FLAGS_HANDOFF),
                    snaps,
                    htoks,
                    rext,
                )
            )
        elif op_tag == SLOT_OP_SAVE:
            pos_v, sflags, tcount, sext_len, r0 = ocur.unpack(_OP_SAVE_HDR)
            if r0 != 0 or tcount == 0 or (sflags & ~SAVE_FLAGS_HANDOFF):
                raise ValueError("invalid Save header")
            targets = [_decode_save_target(ocur) for _ in range(tcount)]
            sext = ocur.take_ext(sext_len)
            ocur.finish_exact()
            ops.append(
                SaveOp(sref, pos_v, bool(sflags & SAVE_FLAGS_HANDOFF), targets, sext)
            )
        elif op_tag == SLOT_OP_RELEASE:
            rel_flags, r0 = ocur.unpack(_OP_RELEASE_HDR)
            if r0 != 0:
                raise ValueError("invalid Release header")
            ocur.finish_exact()
            ops.append(ReleaseOp(sref, rel_flags))
        else:
            raise ValueError(f"unknown SlotOp tag {op_tag}")

    step: StepBatch | None = None
    if has_step == 1:
        (
            mode_w,
            spec_w,
            mcount,
            trows,
            variant,
            ctx_cls,
            row_budget,
            has_width,
            width,
            tok_count,
            step_ext_bytes,
            total_ext_bytes,
            r0,
        ) = cur.unpack(_STEP_HDR)
        if (has_width, width) != (0, 0) and has_width != 1:
            raise ValueError("invalid verify width presence")
        if r0 != 0 or mcount == 0:
            raise ValueError("invalid StepBatch header")
        shape = StepShape(ExecMode(mode_w), mcount, trows, ctx_cls, spec_w, variant)
        members: list[StepMember] = []
        seen_slots: set[SlotRef] = set()
        ranges: list[tuple[int, int]] = []
        allowed_mflags = (
            MEMBER_FLAGS_SAMPLE | MEMBER_FLAGS_SCORES | MEMBER_FLAGS_DEPENDENT_POS
        )
        for _ in range(mcount):
            (
                mslot,
                mgen,
                act_w,
                isrc_w,
                ck_w,
                mr0,
                msw,
                mmaxo,
                mpos,
                mprot,
                ptick,
                pslot,
                pgen,
                mflags,
                toff,
                tlen,
                eoff,
                elen,
                mr1,
            ) = cur.unpack(_STEP_MEMBER)
            if mr0 != 0 or mr1 != 0 or (mflags & ~allowed_mflags):
                raise ValueError("invalid StepMember fields")
            msref = SlotRef(mslot, mgen)
            if msref in seen_slots:
                raise ValueError("duplicate slot_ref in StepBatch")
            seen_slots.add(msref)
            isrc = InputSource(isrc_w)
            ck = ChainResultKind(ck_w)
            if isrc == InputSource.TOKENS:
                if ck != ChainResultKind.NONE or ptick != 0 or pslot != 0 or pgen != 0:
                    raise ValueError("Tokens member has chained fields")
                chained = None
            else:
                if ck == ChainResultKind.NONE or ptick == 0 or tlen != 0:
                    raise ValueError("Chained member invalid")
                chained = ChainedInput(SlotRef(pslot, pgen), ptick, ck)
            if toff + tlen > tok_count:
                raise ValueError("StepMember tokens out of bounds")
            ranges.append((eoff, elen))
            members.append(
                StepMember(
                    msref,
                    StepAction(act_w),
                    isrc,
                    chained,
                    msw,
                    mmaxo,
                    mpos,
                    mprot,
                    mflags,
                    toff,
                    tlen,
                    eoff,
                    elen,
                )
            )
        tokens = cur.take_u32_list(tok_count)
        cur.align_pad8(tok_count * 4)
        ext = cur.take_ext(total_ext_bytes)
        validate_disjoint_exhaustive_ranges(total_ext_bytes, step_ext_bytes, ranges)
        validate_ext_container_framing(ext[:step_ext_bytes])
        for off, ln in ranges:
            validate_ext_container_framing(ext[off : off + ln])
        step = StepBatch(
            shape,
            row_budget,
            width if has_width else None,
            members,
            tokens,
            step_ext_bytes,
            ext,
        )
        step.validate_width()

    submit_ext = cur.take_ext(ext_bytes)
    cur.finish_padded()
    return StepSubmit(ticket, ops, step, submit_ext)


def encode_step_done(done: StepDone) -> bytes:
    if done.ticket <= 0:
        raise ValueError("StepDone ticket must be non-zero")
    _validate_write_receipts(done.writes, done.op_statuses)
    validate_ext_container_framing(done.ext)
    seen_ops: set[int] = set()
    for st in done.op_statuses:
        if st.op_index in seen_ops:
            raise ValueError("StepDone duplicate op_index")
        seen_ops.add(st.op_index)
        if st.status != OpStatusKind.FAILED and st.fault_code != 0:
            raise ValueError("StepDone non-failed op has fault_code")

    out = bytearray()
    out.extend(
        _STEP_DONE_HDR.pack(
            done.ticket,
            len(done.op_statuses),
            len(done.results),
            len(done.writes),
            len(done.ext),
            done.flags,
            0,
        )
    )
    for st in done.op_statuses:
        out.extend(
            _OP_STATUS.pack(
                st.op_index,
                st.slot_ref.slot,
                st.slot_ref.generation,
                int(st.status),
                b"\x00\x00\x00",
                st.fault_code,
                0,
            )
        )
    for w in done.writes:
        out.extend(
            _WRITE_RECEIPT.pack(
                w.op_index,
                w.slot_ref.slot,
                w.slot_ref.generation,
                w.target_index,
                w.kind,
                0,
                0,
                w.written_bytes,
            )
        )
    seen_slots: set[SlotRef] = set()
    for r in done.results:
        if r.slot_ref in seen_slots:
            raise ValueError("StepDone duplicate slot_ref")
        seen_slots.add(r.slot_ref)
        if r.scores and len(r.scores) != len(r.tokens):
            raise ValueError("StepMemberResult scores count mismatch")
        if r.status != MemberStatus.FAULT and r.fault_code != 0:
            raise ValueError("StepMemberResult non-fault status with fault_code")
        validate_ext_container_framing(r.ext)
        out.extend(
            _STEP_MEMBER_RESULT_HDR.pack(
                r.slot_ref.slot,
                r.slot_ref.generation,
                r.committed_pos,
                r.accepted_proposals,
                int(r.finish_reason)
                if r.finish_reason is not None
                else FINISH_REASON_NONE,
                int(r.status),
                r.fault_code,
                len(r.tokens),
                len(r.scores),
                len(r.ext),
                0,
            )
        )
        _pack_u32_list(out, r.tokens)
        _pad8(out, len(r.tokens) * 4)
        _encode_scores(out, r.scores)
        out.extend(r.ext)
    out.extend(done.ext)
    return bytes(out)


def decode_step_done(buf: bytes | bytearray | memoryview) -> StepDone:
    cur = _Cursor(buf)
    ticket, op_cnt, res_cnt, wr_cnt, ext_len, flags, r0 = cur.unpack(_STEP_DONE_HDR)
    if r0 != 0 or ticket == 0:
        raise ValueError("invalid StepDone header")
    op_statuses: list[OpStatus] = []
    seen_ops: set[int] = set()
    for _ in range(op_cnt):
        oidx, sl, sg, st_w, rpad, fcode, r1 = cur.unpack(_OP_STATUS)
        if rpad != b"\x00\x00\x00" or r1 != 0 or oidx in seen_ops:
            raise ValueError("invalid OpStatus")
        seen_ops.add(oidx)
        st = OpStatusKind(st_w)
        if st != OpStatusKind.FAILED and fcode != 0:
            raise ValueError("non-failed OpStatus with fault_code")
        op_statuses.append(OpStatus(oidx, SlotRef(sl, sg), st, fcode))
    writes: list[WriteReceipt] = []
    for _ in range(wr_cnt):
        oidx, sl, sg, tidx, kind, wr0, wr1, wbytes = cur.unpack(_WRITE_RECEIPT)
        if wr0 != 0 or wr1 != 0:
            raise ValueError("WriteReceipt non-zero reserved")
        writes.append(WriteReceipt(oidx, SlotRef(sl, sg), tidx, kind, wbytes))
    _validate_write_receipts(writes, op_statuses)

    results: list[StepMemberResult] = []
    seen_slots: set[SlotRef] = set()
    for _ in range(res_cnt):
        sl, sg, cpos, accp, fr_w, mst_w, fcode, tcnt, scnt, rext_len, mr0 = cur.unpack(
            _STEP_MEMBER_RESULT_HDR
        )
        if mr0 != 0:
            raise ValueError("StepMemberResult non-zero reserved")
        sref = SlotRef(sl, sg)
        if sref in seen_slots:
            raise ValueError("StepDone duplicate slot_ref")
        seen_slots.add(sref)
        fr = None if fr_w == FINISH_REASON_NONE else FinishReason(fr_w)
        mst = MemberStatus(mst_w)
        if mst != MemberStatus.FAULT and fcode != 0:
            raise ValueError("StepMemberResult non-fault fault_code")
        if scnt != 0 and scnt != tcnt:
            raise ValueError("StepMemberResult score_count mismatch")
        toks = cur.take_u32_list(tcnt)
        cur.align_pad8(tcnt * 4)
        scores = _decode_scores(cur, scnt)
        rext = cur.take_ext(rext_len)
        results.append(
            StepMemberResult(sref, cpos, accp, fr, mst, fcode, toks, scores, rext)
        )

    ext = cur.take_ext(ext_len)
    cur.finish_padded()
    return StepDone(ticket, flags, op_statuses, writes, results, ext)


def encode_request_start(req: RequestStart) -> bytes:
    if req.stream_id <= 0:
        raise ValueError("RequestStart stream_id must be non-zero")
    validate_ext_container_framing(req.ext)
    if req.inline_tokens is not None:
        if not req.inline_tokens:
            raise ValueError("RequestStart inline_tokens must be non-empty")
        tsrc = TOKEN_SOURCE_INLINE
        itok_cnt = len(req.inline_tokens)
    elif req.token_slice is not None:
        if (
            req.token_slice.generation <= 0
            or req.token_slice.byte_len <= 0
            or req.token_slice.byte_len % 4 != 0
        ):
            raise ValueError("RequestStart invalid token_slice")
        tsrc = TOKEN_SOURCE_BUFFER_SLICE
        itok_cnt = 0
    else:
        raise ValueError("RequestStart requires inline_tokens or token_slice")

    cont_b = (
        encode_continuation(req.continuation) if req.continuation is not None else b""
    )
    tres_b = bytearray()
    if req.transfer_reservation is not None:
        tr = req.transfer_reservation
        if tr.transfer_id <= 0 or tr.grant_gen <= 0:
            raise ValueError("TransferReservation invalid ids")
        tres_b.extend(
            _TRANSFER_RES_HDR.pack(
                tr.transfer_id, tr.grant_id, tr.grant_gen, tr.flags, len(tr.handle), 0
            )
        )
        tres_b.extend(tr.handle)
        _pad8(tres_b, len(tr.handle))

    ad_b = req.adapter_id.encode("utf-8")
    sc_b = req.cache_scope.encode("utf-8")
    lo = req.attempt.request_id & _U64_MAX
    hi = (req.attempt.request_id >> 64) & _U64_MAX

    out = bytearray()
    out.extend(
        _REQ_START_HDR.pack(
            req.stream_id,
            lo,
            hi,
            req.attempt.dispatch_gen,
            req.attempt.output_epoch,
            req.attempt.replica_incarnation,
            req.attempt.role_gen,
            int(req.role),
            tsrc,
            1 if req.continuation is not None else 0,
            1 if req.transfer_reservation is not None else 0,
            req.priority,
            req.remaining_budget_ms,
            req.initial_credit_tokens,
            req.initial_credit_bytes,
            itok_cnt,
            len(req.artifact_spans),
            len(ad_b),
            len(sc_b),
            len(cont_b),
            len(tres_b),
            len(req.ext),
            0,
        )
    )
    out.extend(ad_b)
    _pad8(out, len(ad_b))
    out.extend(sc_b)
    _pad8(out, len(sc_b))
    if req.inline_tokens is not None:
        _pack_u32_list(out, req.inline_tokens)
        _pad8(out, len(req.inline_tokens) * 4)
    else:
        assert req.token_slice is not None
        out.extend(
            _BUFFER_SLICE.pack(
                req.token_slice.buffer_id,
                req.token_slice.generation,
                req.token_slice.offset,
                req.token_slice.byte_len,
            )
        )
    for sp in req.artifact_spans:
        out.extend(
            _ARTIFACT_SPAN.pack(
                sp.artifact_id, sp.token_offset, sp.token_len, sp.row_offset, sp.row_len
            )
        )
    _encode_gen_spec(out, req.spec)
    out.extend(cont_b)
    out.extend(tres_b)
    out.extend(req.ext)
    return bytes(out)


def decode_request_start(buf: bytes | bytearray | memoryview) -> RequestStart:
    cur = _Cursor(buf)
    (
        sid,
        lo,
        hi,
        dgen,
        oep,
        rinc,
        rgen,
        role_w,
        tsrc,
        has_cont,
        has_tres,
        prio,
        rem_ms,
        ic_tok,
        ic_bytes,
        itok_cnt,
        sp_cnt,
        ad_len,
        sc_len,
        cont_len,
        tres_len,
        ext_len,
        r0,
    ) = cur.unpack(_REQ_START_HDR)
    if r0 != 0 or sid == 0 or has_cont > 1 or has_tres > 1:
        raise ValueError("invalid RequestStart header")
    ad = cur.take_padded_str(ad_len)
    sc = cur.take_padded_str(sc_len)
    if tsrc == TOKEN_SOURCE_INLINE:
        if itok_cnt == 0:
            raise ValueError("RequestStart empty inline tokens")
        itoks: list[int] | None = cur.take_u32_list(itok_cnt)
        cur.align_pad8(itok_cnt * 4)
        tslice = None
    elif tsrc == TOKEN_SOURCE_BUFFER_SLICE:
        if itok_cnt != 0:
            raise ValueError(
                "RequestStart BufferSlice requires inline_token_count == 0"
            )
        bid, bgen, boff, blen = cur.unpack(_BUFFER_SLICE)
        if bgen == 0 or blen == 0 or blen % 4 != 0:
            raise ValueError("RequestStart invalid token_slice")
        itoks = None
        tslice = BufferSlice(bid, bgen, boff, blen)
    else:
        raise ValueError("RequestStart invalid token_source")
    spans = [ArtifactSpan(*cur.unpack(_ARTIFACT_SPAN)) for _ in range(sp_cnt)]
    spec = _decode_gen_spec(cur)
    if has_cont:
        if cont_len % 8 != 0 or cont_len < KEEL_CONTINUATION_HDR_BYTES:
            raise ValueError("RequestStart invalid continuation_bytes")
        cont = decode_continuation(cur.take(cont_len))
    else:
        if cont_len != 0:
            raise ValueError("RequestStart non-zero continuation_bytes when absent")
        cont = None
    if has_tres:
        if tres_len % 8 != 0 or tres_len < KEEL_TRANSFER_RES_HDR_BYTES:
            raise ValueError("RequestStart invalid transfer_res_bytes")
        tcur = _Cursor(cur.take(tres_len))
        tid, gid, ggen, tflags, hlen, tr0 = tcur.unpack(_TRANSFER_RES_HDR)
        if tr0 != 0 or tid == 0 or ggen == 0:
            raise ValueError("TransferReservation invalid")
        handle = tcur.take_padded_bytes(hlen)
        tcur.finish_exact()
        tres = TransferReservation(tid, gid, ggen, tflags, handle)
    else:
        if tres_len != 0:
            raise ValueError("RequestStart non-zero transfer_res_bytes when absent")
        tres = None
    ext = cur.take_ext(ext_len)
    cur.finish_padded()
    return RequestStart(
        sid,
        AttemptId((hi << 64) | lo, dgen, oep, rinc, rgen),
        ExecutionRole(role_w),
        ad,
        sc,
        itoks,
        tslice,
        spans,
        spec,
        cont,
        tres,
        prio,
        rem_ms,
        ic_tok,
        ic_bytes,
        ext,
    )


def encode_request_decision(d: RequestDecision) -> bytes:
    if d.stream_id <= 0:
        raise ValueError("RequestDecision stream_id must be non-zero")
    if d.accepted and d.failure is not None:
        raise ValueError("accepted RequestDecision must not carry failure")
    if not d.accepted and d.failure is None:
        raise ValueError("rejected RequestDecision must carry failure")
    validate_ext_container_framing(d.ext)
    if d.failure is not None:
        f = d.failure
        db = f.detail.encode("utf-8")
        hdr = _REQ_DECISION_HDR.pack(
            d.stream_id,
            0,
            int(f.domain),
            int(f.scope),
            int(f.retryable),
            int(f.mutation_status),
            b"\x00\x00\x00",
            f.code,
            len(db),
            len(d.ext),
            0,
        )
    else:
        db = b""
        hdr = _REQ_DECISION_HDR.pack(
            d.stream_id, 1, 0, 0, 0, 0, b"\x00\x00\x00", 0, 0, len(d.ext), 0
        )
    out = bytearray(hdr)
    out.extend(db)
    _pad8(out, len(db))
    out.extend(d.ext)
    return bytes(out)


def decode_request_decision(buf: bytes | bytearray | memoryview) -> RequestDecision:
    cur = _Cursor(buf)
    sid, acc, dom, sc, ret, mst, r0, code, dlen, elen, r1 = cur.unpack(
        _REQ_DECISION_HDR
    )
    if sid == 0 or acc > 1 or ret > 1 or r0 != b"\x00\x00\x00" or r1 != 0:
        raise ValueError("invalid RequestDecision header")
    detail = cur.take_padded_str(dlen)
    ext = cur.take_ext(elen)
    cur.finish_padded()
    fdom, fsc, fmst = FaultDomain(dom), FaultScope(sc), MutationStatus(mst)
    if acc == 1:
        if (
            fdom != FaultDomain.NONE
            or fsc != FaultScope.NONE
            or ret != 0
            or fmst != MutationStatus.NONE
            or code != 0
            or detail
        ):
            raise ValueError("accepted RequestDecision has error fields")
        return RequestDecision(sid, True, None, ext)
    return RequestDecision(
        sid, False, StructuredFailure(fdom, code, fsc, bool(ret), fmst, detail), ext
    )


def encode_request_cancel(c: RequestCancel) -> bytes:
    if c.stream_id <= 0:
        raise ValueError("RequestCancel stream_id must be non-zero")
    return _REQ_CANCEL.pack(c.stream_id, int(c.reason), 0)


def decode_request_cancel(buf: bytes | bytearray | memoryview) -> RequestCancel:
    cur = _Cursor(buf)
    sid, reason, r0 = cur.unpack(_REQ_CANCEL)
    if sid == 0 or r0 != 0:
        raise ValueError("invalid RequestCancel")
    cur.finish_padded()
    return RequestCancel(sid, CancelReason(reason))


def encode_request_delta(d: RequestDelta) -> bytes:
    if d.stream_id <= 0 or not d.tokens:
        raise ValueError("RequestDelta invalid stream_id or empty tokens")
    if d.scores and len(d.scores) != len(d.tokens):
        raise ValueError("RequestDelta scores count mismatch")
    validate_ext_container_framing(d.ext)
    cached = UNKNOWN_COUNT_U32 if d.cached_tokens is None else d.cached_tokens
    out = bytearray(
        _REQ_DELTA_HDR.pack(
            d.stream_id,
            d.sequence,
            d.prompt_progress,
            d.first_index,
            len(d.tokens),
            len(d.scores),
            cached,
            len(d.ext),
            0,
        )
    )
    _pack_u32_list(out, d.tokens)
    _pad8(out, len(d.tokens) * 4)
    _encode_scores(out, d.scores)
    out.extend(d.ext)
    return bytes(out)


def decode_request_delta(buf: bytes | bytearray | memoryview) -> RequestDelta:
    cur = _Cursor(buf)
    sid, seq, pprog, fidx, tcnt, scnt, cached, elen, r0 = cur.unpack(_REQ_DELTA_HDR)
    if sid == 0 or tcnt == 0 or r0 != 0 or (scnt != 0 and scnt != tcnt):
        raise ValueError("invalid RequestDelta header")
    toks = cur.take_u32_list(tcnt)
    cur.align_pad8(tcnt * 4)
    scores = _decode_scores(cur, scnt)
    ext = cur.take_ext(elen)
    cur.finish_padded()
    return RequestDelta(
        sid,
        seq,
        pprog,
        fidx,
        toks,
        scores,
        None if cached == UNKNOWN_COUNT_U32 else cached,
        ext,
    )


def encode_credit(c: Credit) -> bytes:
    if c.stream_id <= 0:
        raise ValueError("Credit stream_id must be non-zero")
    return _CREDIT.pack(c.stream_id, c.cumulative_tokens, c.cumulative_bytes)


def decode_credit(buf: bytes | bytearray | memoryview) -> Credit:
    cur = _Cursor(buf)
    sid, ct, cb = cur.unpack(_CREDIT)
    if sid == 0:
        raise ValueError("Credit stream_id must be non-zero")
    cur.finish_padded()
    return Credit(sid, ct, cb)


def encode_request_end(e: RequestEnd) -> bytes:
    if e.stream_id <= 0:
        raise ValueError("RequestEnd stream_id must be non-zero")
    if e.outcome == RequestOutcome.ERROR and e.failure is None:
        raise ValueError("RequestEnd Error outcome requires failure")
    validate_ext_container_framing(e.ext)
    cut_b = encode_continuation(e.cut) if e.cut is not None else b""
    if e.failure is not None:
        f = e.failure
        db = f.detail.encode("utf-8")
        dom, sc, ret, mst, code = (
            int(f.domain),
            int(f.scope),
            int(f.retryable),
            int(f.mutation_status),
            f.code,
        )
    else:
        db = b""
        dom = sc = ret = mst = code = 0
    out = bytearray(
        _REQ_END_HDR.pack(
            e.stream_id,
            e.next_sequence,
            e.usage.prompt_tokens,
            e.usage.generated_tokens,
            UNKNOWN_COUNT_U64
            if e.usage.cached_tokens is None
            else e.usage.cached_tokens,
            UNKNOWN_COUNT_U64
            if e.usage.replayed_tokens is None
            else e.usage.replayed_tokens,
            e.final_count,
            int(e.outcome),
            dom,
            sc,
            ret,
            mst,
            1 if e.cut is not None else 0,
            0,
            code,
            len(db),
            len(cut_b),
            len(e.ext),
            0,
        )
    )
    out.extend(db)
    _pad8(out, len(db))
    out.extend(cut_b)
    out.extend(e.ext)
    return bytes(out)


def decode_request_end(buf: bytes | bytearray | memoryview) -> RequestEnd:
    cur = _Cursor(buf)
    (
        sid,
        nseq,
        ptok,
        gtok,
        ctok,
        rtok,
        fcnt,
        out_w,
        dom,
        sc,
        ret,
        mst,
        has_cut,
        r0,
        code,
        dlen,
        clen,
        elen,
        r1,
    ) = cur.unpack(_REQ_END_HDR)
    if sid == 0 or ret > 1 or has_cut > 1 or r0 != 0 or r1 != 0:
        raise ValueError("invalid RequestEnd header")
    outcome = RequestOutcome(out_w)
    fdom, fsc, fmst = FaultDomain(dom), FaultScope(sc), MutationStatus(mst)
    detail = cur.take_padded_str(dlen)
    if has_cut:
        if clen % 8 != 0 or clen < KEEL_CONTINUATION_HDR_BYTES:
            raise ValueError("RequestEnd invalid cut_bytes")
        cut = decode_continuation(cur.take(clen))
    else:
        if clen != 0:
            raise ValueError("RequestEnd non-zero cut_bytes when absent")
        cut = None
    ext = cur.take_ext(elen)
    cur.finish_padded()
    has_err = (
        fdom != FaultDomain.NONE or fsc != FaultScope.NONE or code != 0 or bool(detail)
    )
    failure = (
        StructuredFailure(fdom, code, fsc, bool(ret), fmst, detail) if has_err else None
    )
    if outcome == RequestOutcome.ERROR and failure is None:
        raise ValueError("RequestEnd Error outcome missing failure")
    return RequestEnd(
        sid,
        nseq,
        fcnt,
        outcome,
        RequestUsage(
            ptok,
            gtok,
            None if ctok == UNKNOWN_COUNT_U64 else ctok,
            None if rtok == UNKNOWN_COUNT_U64 else rtok,
        ),
        failure,
        cut,
        ext,
    )


def encode_aux_submit(a: AuxSubmit) -> bytes:
    if a.ticket <= 0 or a.task_schema_id <= 0:
        raise ValueError("AuxSubmit invalid ticket or task_schema_id")
    for dep in a.dependencies:
        if dep <= 0 or dep >= a.ticket:
            raise ValueError("AuxSubmit dependency must precede ticket")
    validate_ext_container_framing(a.ext)
    out = bytearray(
        _AUX_SUBMIT_HDR.pack(
            a.ticket,
            a.task_schema_id,
            a.flags,
            len(a.input_slices),
            len(a.output_grants),
            len(a.artifact_keys),
            len(a.dependencies),
            len(a.metadata),
            len(a.ext),
            0,
        )
    )
    for s in a.input_slices:
        out.extend(_BUFFER_SLICE.pack(s.buffer_id, s.generation, s.offset, s.byte_len))
    for g in a.output_grants:
        out.extend(_BUFFER_SLICE.pack(g.buffer_id, g.generation, g.offset, g.byte_len))
    for k in a.artifact_keys:
        out.extend(
            _ARTIFACT_KEY.pack(
                k.artifact_id, k.content_digest, k.scope_digest, k.encoder_digest
            )
        )
    if a.dependencies:
        out.extend(struct.pack(f"<{len(a.dependencies)}Q", *a.dependencies))
    out.extend(a.metadata)
    _pad8(out, len(a.metadata))
    out.extend(a.ext)
    return bytes(out)


def decode_aux_submit(buf: bytes | bytearray | memoryview) -> AuxSubmit:
    cur = _Cursor(buf)
    tick, tsid, flags, icnt, ocnt, kcnt, dcnt, mlen, elen, r0 = cur.unpack(
        _AUX_SUBMIT_HDR
    )
    if r0 != 0 or tick == 0 or tsid == 0:
        raise ValueError("invalid AuxSubmit header")
    ins = [BufferSlice(*cur.unpack(_BUFFER_SLICE)) for _ in range(icnt)]
    outs = [BufferSlice(*cur.unpack(_BUFFER_SLICE)) for _ in range(ocnt)]
    keys = [ArtifactKey(*cur.unpack(_ARTIFACT_KEY)) for _ in range(kcnt)]
    deps = cur.take_u64_list(dcnt)
    for d in deps:
        if d == 0 or d >= tick:
            raise ValueError("AuxSubmit invalid dependency")
    meta = cur.take_padded_bytes(mlen)
    ext = cur.take_ext(elen)
    cur.finish_padded()
    return AuxSubmit(tick, tsid, flags, ins, outs, keys, deps, meta, ext)


def encode_aux_done(d: AuxDone) -> bytes:
    if d.ticket <= 0:
        raise ValueError("AuxDone ticket must be non-zero")
    validate_ext_container_framing(d.ext)
    flags = AUX_DONE_FLAGS_READERS_RELEASED if d.readers_released else 0
    out = bytearray(_AUX_DONE_HDR.pack(d.ticket, len(d.items), flags, len(d.ext), 0))
    for it in d.items:
        if (
            len(it.artifact_id) != 16
            or not 0 <= it.flags <= 255
            or it.valid_offset < 0
            or it.valid_bytes < 0
            or it.valid_offset + it.valid_bytes > _U64_MAX
        ):
            raise ValueError("invalid AuxItemResult artifact or range")
        out.extend(
            _AUX_ITEM_RESULT.pack(
                it.artifact_id,
                int(it.status),
                it.flags,
                it.fault_code,
                it.valid_offset,
                it.valid_bytes,
            )
        )
    out.extend(d.ext)
    return bytes(out)


def decode_aux_done(buf: bytes | bytearray | memoryview) -> AuxDone:
    cur = _Cursor(buf)
    tick, icnt, flags, elen, r0 = cur.unpack(_AUX_DONE_HDR)
    if r0 != 0 or tick == 0 or (flags & ~AUX_DONE_FLAGS_READERS_RELEASED):
        raise ValueError("invalid AuxDone header")
    items: list[AuxItemResult] = []
    for _ in range(icnt):
        raw = cur.take(_AUX_ITEM_RESULT.size)
        aid, st_w, item_flags, fcode, voff, vbytes = _AUX_ITEM_RESULT.unpack(raw)
        if any(raw[18:20]) or voff + vbytes >= 1 << 64:
            raise ValueError("invalid AuxItemResult reserved bytes or range")
        items.append(
            AuxItemResult(aid, AuxItemStatus(st_w), item_flags, fcode, voff, vbytes)
        )
    ext = cur.take_ext(elen)
    cur.finish_padded()
    return AuxDone(tick, bool(flags & AUX_DONE_FLAGS_READERS_RELEASED), items, ext)


def encode_transfer_command(c: TransferCommand) -> bytes:
    if c.ticket <= 0 or c.transfer_id <= 0 or len(c.manifest_digest) != 32:
        raise ValueError("invalid TransferCommand")
    validate_ext_container_framing(c.ext)
    out = bytearray(
        _TRANSFER_CMD_HDR.pack(
            c.ticket,
            c.transfer_id,
            int(c.op),
            1 if c.has_manifest else 0,
            0,
            c.src_grant_gen,
            c.dst_grant_gen,
            c.flags,
            c.manifest_digest,
            c.stream_id,
            len(c.ranges),
            len(c.opaque_handle),
            len(c.ext),
            0,
        )
    )
    for r in c.ranges:
        out.extend(
            _TRANSFER_RANGE.pack(
                r.kind,
                r.part_id,
                r.src_rank,
                r.dst_rank,
                r.src_region_gen,
                r.dst_region_gen,
                0,
                r.logical_start,
                r.logical_len,
                r.byte_offset,
                r.byte_len,
            )
        )
    out.extend(c.opaque_handle)
    _pad8(out, len(c.opaque_handle))
    out.extend(c.ext)
    return bytes(out)


def decode_transfer_command(buf: bytes | bytearray | memoryview) -> TransferCommand:
    cur = _Cursor(buf)
    (
        tick,
        tid,
        op_w,
        hman,
        r0,
        sgen,
        dgen,
        flags,
        mdig,
        sid,
        rcnt,
        hlen,
        elen,
        r1,
    ) = cur.unpack(_TRANSFER_CMD_HDR)
    if tick == 0 or tid == 0 or hman > 1 or r0 != 0 or r1 != 0:
        raise ValueError("invalid TransferCommand header")
    ranges: list[TransferRange] = []
    for _ in range(rcnt):
        kind, pid, sr, dr, srg, drg, rr0, ls, ll, bo, bl = cur.unpack(_TRANSFER_RANGE)
        if rr0 != 0:
            raise ValueError("TransferRange non-zero reserved")
        ranges.append(TransferRange(kind, pid, sr, dr, srg, drg, ls, ll, bo, bl))
    handle = cur.take_padded_bytes(hlen)
    ext = cur.take_ext(elen)
    cur.finish_padded()
    return TransferCommand(
        tick,
        tid,
        TransferOp(op_w),
        bool(hman),
        sgen,
        dgen,
        flags,
        mdig,
        sid,
        ranges,
        handle,
        ext,
    )


def encode_transfer_result(r: TransferResult) -> bytes:
    if r.ticket <= 0 or r.transfer_id <= 0 or len(r.manifest_digest) != 32:
        raise ValueError("invalid TransferResult")
    validate_ext_container_framing(r.ext)
    if r.failure is not None:
        f = r.failure
        db = f.detail.encode("utf-8")
        dom, sc, ret, mst, code = (
            int(f.domain),
            int(f.scope),
            int(f.retryable),
            int(f.mutation_status),
            f.code,
        )
    else:
        db = b""
        dom = sc = ret = mst = code = 0
    out = bytearray(
        _TRANSFER_RESULT_HDR.pack(
            r.ticket,
            r.transfer_id,
            int(r.op),
            int(r.status),
            dom,
            sc,
            ret,
            mst,
            0,
            code,
            r.grant_gen,
            r.manifest_digest,
            r.bytes_transferred,
            len(r.opaque_handle),
            len(db),
            len(r.ext),
            0,
        )
    )
    out.extend(r.opaque_handle)
    _pad8(out, len(r.opaque_handle))
    out.extend(db)
    _pad8(out, len(db))
    out.extend(r.ext)
    return bytes(out)


def decode_transfer_result(buf: bytes | bytearray | memoryview) -> TransferResult:
    cur = _Cursor(buf)
    (
        tick,
        tid,
        op_w,
        st_w,
        dom,
        sc,
        ret,
        mst,
        r0,
        code,
        ggen,
        mdig,
        bxfer,
        hlen,
        dlen,
        elen,
        r1,
    ) = cur.unpack(_TRANSFER_RESULT_HDR)
    if tick == 0 or tid == 0 or ret > 1 or r0 != 0 or r1 != 0:
        raise ValueError("invalid TransferResult header")
    handle = cur.take_padded_bytes(hlen)
    detail = cur.take_padded_str(dlen)
    ext = cur.take_ext(elen)
    cur.finish_padded()
    fdom, fsc, fmst = FaultDomain(dom), FaultScope(sc), MutationStatus(mst)
    has_err = (
        fdom != FaultDomain.NONE or fsc != FaultScope.NONE or code != 0 or bool(detail)
    )
    failure = (
        StructuredFailure(fdom, code, fsc, bool(ret), fmst, detail) if has_err else None
    )
    return TransferResult(
        tick,
        tid,
        TransferOp(op_w),
        TransferStatus(st_w),
        ggen,
        mdig,
        bxfer,
        handle,
        failure,
        ext,
    )


def encode_cache_sync(s: CacheSync) -> bytes:
    validate_ext_container_framing(s.ext)
    sb = s.scope.encode("utf-8")
    out = bytearray(
        _CACHE_SYNC_HDR.pack(
            s.feed_incarnation,
            s.after_sequence,
            int(s.op),
            b"\x00\x00\x00",
            len(sb),
            len(s.ext),
            0,
        )
    )
    out.extend(sb)
    _pad8(out, len(sb))
    out.extend(s.ext)
    return bytes(out)


def decode_cache_sync(buf: bytes | bytearray | memoryview) -> CacheSync:
    cur = _Cursor(buf)
    finc, aseq, op_w, rpad, slen, elen, r1 = cur.unpack(_CACHE_SYNC_HDR)
    if rpad != b"\x00\x00\x00" or r1 != 0:
        raise ValueError("invalid CacheSync header")
    scope = cur.take_padded_str(slen)
    ext = cur.take_ext(elen)
    cur.finish_padded()
    return CacheSync(finc, aseq, CacheSyncOp(op_w), scope, ext)


def encode_cache_event(e: CacheEvent) -> bytes:
    validate_ext_container_framing(e.ext)
    flags = 0
    if e.parent_key is not None:
        if len(e.parent_key) != 32:
            raise ValueError("CacheEvent parent_key must be 32 bytes")
        flags |= CACHE_EVENT_FLAGS_HAS_PARENT_KEY
        pk = e.parent_key
    else:
        pk = b"\x00" * 32
    if e.gap_reset:
        flags |= CACHE_EVENT_FLAGS_GAP_RESET
    sb = e.scope.encode("utf-8")
    ksb = e.key_space.encode("utf-8")
    out = bytearray(
        _CACHE_EVENT_HDR.pack(
            e.feed_incarnation,
            e.sequence,
            int(e.kind),
            int(e.medium),
            flags,
            e.group_id,
            e.depth,
            len(e.block_keys),
            pk,
            len(sb),
            len(ksb),
            len(e.ext),
            0,
        )
    )
    out.extend(sb)
    _pad8(out, len(sb))
    out.extend(ksb)
    _pad8(out, len(ksb))
    for k in e.block_keys:
        if len(k) != 32:
            raise ValueError("CacheEvent block_key must be 32 bytes")
        out.extend(k)
    out.extend(e.ext)
    return bytes(out)


def decode_cache_event(buf: bytes | bytearray | memoryview) -> CacheEvent:
    cur = _Cursor(buf)
    finc, seq, ek_w, med_w, flags, gid, depth, kcnt, pk_raw, slen, kslen, elen, r0 = (
        cur.unpack(_CACHE_EVENT_HDR)
    )
    allowed = CACHE_EVENT_FLAGS_HAS_PARENT_KEY | CACHE_EVENT_FLAGS_GAP_RESET
    if r0 != 0 or (flags & ~allowed):
        raise ValueError("invalid CacheEvent header")
    if flags & CACHE_EVENT_FLAGS_HAS_PARENT_KEY:
        pk: bytes | None = pk_raw
    else:
        if pk_raw != b"\x00" * 32:
            raise ValueError("CacheEvent non-zero parent_key without flag")
        pk = None
    scope = cur.take_padded_str(slen)
    kspace = cur.take_padded_str(kslen)
    bkeys = [bytes(cur.take(32)) for _ in range(kcnt)]
    ext = cur.take_ext(elen)
    cur.finish_padded()
    return CacheEvent(
        finc,
        seq,
        CacheEventKind(ek_w),
        CacheMedium(med_w),
        bool(flags & CACHE_EVENT_FLAGS_GAP_RESET),
        gid,
        depth,
        pk,
        scope,
        kspace,
        bkeys,
        ext,
    )


def encode_aux_cancel(c: AuxCancel) -> bytes:
    if c.ticket <= 0:
        raise ValueError("AuxCancel ticket must be non-zero")
    return _AUX_CANCEL.pack(c.ticket, int(c.reason), 0)


def decode_aux_cancel(buf: bytes | bytearray | memoryview) -> AuxCancel:
    cur = _Cursor(buf)
    tick, reason, r0 = cur.unpack(_AUX_CANCEL)
    if tick == 0 or r0 != 0:
        raise ValueError("invalid AuxCancel")
    cur.finish_padded()
    return AuxCancel(tick, CancelReason(reason))


def encode_pressure(p: PressureSample) -> bytes:
    validate_ext_container_framing(p.ext)
    flags = 0
    if p.free_blocks is not None:
        flags |= PRESSURE_FLAGS_HAS_FREE_BLOCKS
        fb = p.free_blocks
    else:
        fb = UNKNOWN_COUNT_U64
    if p.free_bytes is not None:
        flags |= PRESSURE_FLAGS_HAS_FREE_BYTES
        fby = p.free_bytes
    else:
        fby = UNKNOWN_COUNT_U64
    out = bytearray(
        _PRESSURE_HDR.pack(
            p.incarnation,
            p.sequence,
            p.interval_ms,
            p.active_requests,
            p.queued_requests,
            int(p.throttle_state),
            flags,
            0,
            p.queued_tokens,
            p.active_tokens,
            fb,
            fby,
            len(p.ext),
            0,
        )
    )
    out.extend(p.ext)
    return bytes(out)


def decode_pressure(buf: bytes | bytearray | memoryview) -> PressureSample:
    cur = _Cursor(buf)
    (
        inc,
        seq,
        iv,
        areq,
        qreq,
        tst_w,
        flags,
        r0,
        qtok,
        atok,
        fb_raw,
        fby_raw,
        elen,
        r1,
    ) = cur.unpack(_PRESSURE_HDR)
    allowed = PRESSURE_FLAGS_HAS_FREE_BLOCKS | PRESSURE_FLAGS_HAS_FREE_BYTES
    if r0 != 0 or r1 != 0 or (flags & ~allowed):
        raise ValueError("invalid Pressure header")
    ext = cur.take_ext(elen)
    cur.finish_padded()
    if flags & PRESSURE_FLAGS_HAS_FREE_BLOCKS:
        fb: int | None = fb_raw
    else:
        if fb_raw != UNKNOWN_COUNT_U64:
            raise ValueError("Pressure absent free_blocks must carry UNKNOWN_COUNT_U64")
        fb = None
    if flags & PRESSURE_FLAGS_HAS_FREE_BYTES:
        fby: int | None = fby_raw
    else:
        if fby_raw != UNKNOWN_COUNT_U64:
            raise ValueError("Pressure absent free_bytes must carry UNKNOWN_COUNT_U64")
        fby = None
    return PressureSample(
        inc, seq, iv, areq, qreq, ThrottleState(tst_w), qtok, atok, fb, fby, ext
    )


# ---------------------------------------------------------------------------
# Ring message dispatch


def decode_ring_message(tag: int, buf: bytes | bytearray | memoryview) -> Any:
    if tag == RING_TAG_STEP_SUBMIT:
        return decode_step_submit(buf)
    if tag == RING_TAG_STEP_DONE:
        return decode_step_done(buf)
    if tag == RING_TAG_REQUEST_START:
        return decode_request_start(buf)
    if tag == RING_TAG_REQUEST_DECISION:
        return decode_request_decision(buf)
    if tag == RING_TAG_REQUEST_CANCEL:
        return decode_request_cancel(buf)
    if tag == RING_TAG_REQUEST_DELTA:
        return decode_request_delta(buf)
    if tag == RING_TAG_CREDIT:
        return decode_credit(buf)
    if tag == RING_TAG_REQUEST_END:
        return decode_request_end(buf)
    if tag == RING_TAG_AUX_SUBMIT:
        return decode_aux_submit(buf)
    if tag == RING_TAG_AUX_DONE:
        return decode_aux_done(buf)
    if tag == RING_TAG_TRANSFER_COMMAND:
        return decode_transfer_command(buf)
    if tag == RING_TAG_TRANSFER_RESULT:
        return decode_transfer_result(buf)
    if tag == RING_TAG_CACHE_SYNC:
        return decode_cache_sync(buf)
    if tag == RING_TAG_CACHE_EVENT:
        return decode_cache_event(buf)
    if tag == RING_TAG_AUX_CANCEL:
        return decode_aux_cancel(buf)
    if tag == RING_TAG_PRESSURE:
        return decode_pressure(buf)
    raise ValueError(f"unknown ring record tag {tag}")


def encode_ring_message(msg: Any) -> tuple[int, bytes]:
    if isinstance(msg, StepSubmit):
        return RING_TAG_STEP_SUBMIT, encode_step_submit(msg)
    if isinstance(msg, StepDone):
        return RING_TAG_STEP_DONE, encode_step_done(msg)
    if isinstance(msg, RequestStart):
        return RING_TAG_REQUEST_START, encode_request_start(msg)
    if isinstance(msg, RequestDecision):
        return RING_TAG_REQUEST_DECISION, encode_request_decision(msg)
    if isinstance(msg, RequestCancel):
        return RING_TAG_REQUEST_CANCEL, encode_request_cancel(msg)
    if isinstance(msg, RequestDelta):
        return RING_TAG_REQUEST_DELTA, encode_request_delta(msg)
    if isinstance(msg, Credit):
        return RING_TAG_CREDIT, encode_credit(msg)
    if isinstance(msg, RequestEnd):
        return RING_TAG_REQUEST_END, encode_request_end(msg)
    if isinstance(msg, AuxSubmit):
        return RING_TAG_AUX_SUBMIT, encode_aux_submit(msg)
    if isinstance(msg, AuxDone):
        return RING_TAG_AUX_DONE, encode_aux_done(msg)
    if isinstance(msg, TransferCommand):
        return RING_TAG_TRANSFER_COMMAND, encode_transfer_command(msg)
    if isinstance(msg, TransferResult):
        return RING_TAG_TRANSFER_RESULT, encode_transfer_result(msg)
    if isinstance(msg, CacheSync):
        return RING_TAG_CACHE_SYNC, encode_cache_sync(msg)
    if isinstance(msg, CacheEvent):
        return RING_TAG_CACHE_EVENT, encode_cache_event(msg)
    if isinstance(msg, AuxCancel):
        return RING_TAG_AUX_CANCEL, encode_aux_cancel(msg)
    if isinstance(msg, PressureSample):
        return RING_TAG_PRESSURE, encode_pressure(msg)
    raise TypeError(f"unsupported ring message type {type(msg)}")


# ---------------------------------------------------------------------------
# Standard `std.*` Payload Codecs
# ---------------------------------------------------------------------------


_STANDARD_FORMATS = {
    sc.CONSTRAINT_FORMAT_JSON_OBJECT: "json_object",
    sc.CONSTRAINT_FORMAT_JSON_SCHEMA: "json_schema",
    sc.CONSTRAINT_FORMAT_REGEX: "regex",
    sc.CONSTRAINT_FORMAT_GRAMMAR: "grammar",
    sc.CONSTRAINT_FORMAT_STRUCTURAL_TAG: "structural_tag",
}


@dataclass(frozen=True, slots=True)
class StdConstraint:
    """The custom payload stays opaque to the SDK."""

    format: int
    activation: int
    payload: str
    digest: bytes
    trigger_token_ids: tuple[int, ...] = ()
    bound_token_id: int | None = None
    fallback: tuple[int, str] | None = None
    custom: tuple[int, int, bytes] | None = None

    def capability(self) -> str:
        if self.format == sc.CONSTRAINT_FORMAT_CUSTOM and self.custom is not None:
            format_id, limit, digest = self.custom
            return f"custom:{format_id}:{digest.hex()}:{limit}"
        return _STANDARD_FORMATS[self.format]

    def validate(self) -> None:
        count = len(self.trigger_token_ids)
        triggered = self.activation == sc.CONSTRAINT_ACTIVATION_TRIGGERED
        if (
            self.activation
            not in (
                sc.CONSTRAINT_ACTIVATION_IMMEDIATE,
                sc.CONSTRAINT_ACTIVATION_AFTER_REASONING,
                sc.CONSTRAINT_ACTIVATION_TRIGGERED,
            )
            or count > 16
            or triggered != bool(count)
            or (
                self.bound_token_id is not None
                and (not triggered or not 0 <= self.bound_token_id < _U32_MAX)
            )
            or len(self.digest) != 16
            or any(not 0 <= token <= _U32_MAX for token in self.trigger_token_ids)
        ):
            raise ValueError("invalid constraint header")
        size = STD_CONSTRAINT_HDR.size + 4 * count
        for fmt, text in [(self.format, self.payload)] + (
            [self.fallback] if self.fallback else []
        ):
            if bool(text) == (fmt == sc.CONSTRAINT_FORMAT_JSON_OBJECT):
                raise ValueError("invalid constraint payload length")
            size += len(text.encode())
        if self.fallback is not None and self.fallback[0] not in _STANDARD_FORMATS:
            raise ValueError("fallback requires a standard format")
        if self.format == sc.CONSTRAINT_FORMAT_CUSTOM and self.custom is not None:
            format_id, limit, digest = self.custom
            if (
                not 0 < format_id <= _U32_MAX
                or len(digest) != 32
                or not any(digest)
                or not len(self.payload.encode()) <= limit <= 524288
            ):
                raise ValueError("invalid custom constraint descriptor")
            size += CUSTOM_CONSTRAINT.size
        elif self.format not in _STANDARD_FORMATS or self.custom is not None:
            raise ValueError("invalid constraint format")
        if size > 524288:
            raise ValueError("constraint exceeds size limit")


def encode_std_constraint(value: StdConstraint) -> bytes:
    value.validate()
    prefix = CUSTOM_CONSTRAINT.pack(*value.custom) if value.custom else b""
    payload = prefix + value.payload.encode()
    fallback, text = value.fallback or (0, "")
    raw = text.encode()
    count = len(value.trigger_token_ids)
    header = STD_CONSTRAINT_HDR.pack(
        value.format,
        value.activation,
        fallback,
        count,
        _U32_MAX if value.bound_token_id is None else value.bound_token_id,
        len(payload),
        len(raw),
        value.digest,
    )
    return header + struct.pack(f"<{count}I", *value.trigger_token_ids) + payload + raw


def decode_std_constraint(buf: bytes | memoryview) -> StdConstraint:
    if not STD_CONSTRAINT_HDR.size <= len(buf) <= 524288:
        raise ValueError("invalid constraint record size")
    cur = _Cursor(buf)
    fmt, activation, fallback, count, bound, size, tail, digest = cur.unpack(
        STD_CONSTRAINT_HDR
    )
    if count > 16 or not fallback and tail:
        raise ValueError("invalid constraint lengths")
    triggers = tuple(cur.take_u32_list(count))
    payload = cur.take(size)
    custom = None
    if fmt == sc.CONSTRAINT_FORMAT_CUSTOM:
        if size < CUSTOM_CONSTRAINT.size:
            raise ValueError("truncated custom constraint")
        custom = CUSTOM_CONSTRAINT.unpack_from(payload)
        payload = payload[CUSTOM_CONSTRAINT.size :]
    value = StdConstraint(
        fmt,
        activation,
        bytes(payload).decode(),
        digest,
        triggers,
        None if bound == _U32_MAX else bound,
        (fallback, bytes(cur.take(tail)).decode()) if fallback else None,
        custom,
    )
    cur.finish_exact()
    value.validate()
    return value


COMPILED_CONSTRAINT = "compiled_v1"
PROGRAM_LOCATOR_MAGIC = b"KCP1"
MAX_LOCAL_LOCATOR = 4 + 32 + 107


@dataclass(frozen=True, slots=True)
class ProgramLocator:
    """Local compiled_v1 program locator carried in std.constraint_compile metadata."""

    digest: bytes
    name: bytes

    @property
    def address(self) -> bytes:
        return b"\0" + self.name

    def validate(self) -> None:
        if (
            len(self.digest) != 32
            or not 1 <= len(self.name) <= 107
            or b"\0" in self.name
            or not self.name.isascii()
        ):
            raise ValueError("invalid program locator")

    def encode(self) -> bytes:
        self.validate()
        return PROGRAM_LOCATOR_MAGIC + self.digest + self.name

    @classmethod
    def decode(cls, raw: bytes | memoryview) -> ProgramLocator:
        buf = bytes(raw)
        if (
            len(buf) > MAX_LOCAL_LOCATOR
            or not buf.startswith(PROGRAM_LOCATOR_MAGIC)
            or len(buf) < 37
        ):
            raise ValueError("invalid program locator")
        loc = cls(buf[4:36], buf[36:])
        loc.validate()
        return loc


def encode_constraint_compile(
    replay_tokens: tuple[int, ...] | list[int],
    constraint: StdConstraint,
    locator: ProgramLocator | bytes | None = None,
) -> bytes:
    if len(replay_tokens) > 16 or any(
        not 0 <= token <= _U32_MAX for token in replay_tokens
    ):
        raise ValueError("invalid replay token list")
    if isinstance(locator, ProgramLocator):
        loc_raw = locator.encode()
    elif locator:
        loc_raw = ProgramLocator.decode(locator).encode()
    else:
        loc_raw = b""
    body = encode_std_constraint(constraint)
    out = (
        struct.pack(f"<II{len(replay_tokens)}I", len(replay_tokens), len(loc_raw), *replay_tokens)
        + loc_raw
        + body
    )
    if len(out) > 524360:
        raise ValueError("constraint compile metadata exceeds size limit")
    return out


def decode_constraint_compile(
    metadata: bytes | memoryview,
) -> tuple[tuple[int, ...], ProgramLocator | None, StdConstraint]:
    if not 8 <= len(metadata) <= 524360:
        raise ValueError("invalid constraint compile metadata")
    count, locator_bytes = struct.unpack_from("<II", metadata)
    start = 8 + count * 4
    if (
        count > 16
        or locator_bytes > MAX_LOCAL_LOCATOR
        or len(metadata) < start + locator_bytes
    ):
        raise ValueError("invalid constraint compile header")
    replay = struct.unpack_from(f"<{count}I", metadata, 8) if count else ()
    locator = (
        ProgramLocator.decode(metadata[start : start + locator_bytes])
        if locator_bytes
        else None
    )
    return (
        replay,
        locator,
        decode_std_constraint(metadata[start + locator_bytes :]),
    )


def encode_std_penalties(
    rep: float, pres: float, freq: float, history_scope: int
) -> bytes:
    _check_finite(rep, "repetition_penalty")
    _check_finite(pres, "presence_penalty")
    _check_finite(freq, "frequency_penalty")
    if rep <= 0.0 or history_scope not in (0, 1):
        raise ValueError("invalid std.penalties")
    return _STD_PENALTIES.pack(rep, pres, freq, history_scope, b"\x00\x00\x00")


def decode_std_penalties(buf: bytes | memoryview) -> tuple[float, float, float, int]:
    if len(buf) != KEEL_STD_PENALTIES_BYTES:
        raise ValueError("invalid std.penalties length")
    rep, pres, freq, hsc, res = _STD_PENALTIES.unpack(buf)
    if res != b"\x00\x00\x00" or rep <= 0.0 or hsc not in (0, 1):
        raise ValueError("invalid std.penalties")
    _check_finite(rep, "repetition_penalty")
    _check_finite(pres, "presence_penalty")
    _check_finite(freq, "frequency_penalty")
    return rep, pres, freq, hsc


def encode_std_min_p(min_p: float) -> bytes:
    _check_finite(min_p, "min_p")
    if not (0.0 <= min_p <= 1.0):
        raise ValueError("min_p out of [0, 1]")
    return _STD_MIN_P.pack(min_p, 0)


def decode_std_min_p(buf: bytes | memoryview) -> float:
    if len(buf) != KEEL_STD_MIN_P_BYTES:
        raise ValueError("invalid std.min_p length")
    val, res = _STD_MIN_P.unpack(buf)
    if res != 0 or not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError("invalid std.min_p")
    return val


def encode_std_artifact_spans(spans: list[ArtifactSpan]) -> bytes:
    out = bytearray(_STD_ARTIFACT_SPAN_HDR.pack(len(spans), 0))
    for s in spans:
        out.extend(
            _ARTIFACT_SPAN.pack(
                s.artifact_id, s.token_offset, s.token_len, s.row_offset, s.row_len
            )
        )
    return bytes(out)


def decode_std_artifact_spans(buf: bytes | memoryview) -> list[ArtifactSpan]:
    cur = _Cursor(buf)
    cnt, r0 = cur.unpack(_STD_ARTIFACT_SPAN_HDR)
    if r0 != 0:
        raise ValueError("std.artifact_span non-zero reserved")
    out = [ArtifactSpan(*cur.unpack(_ARTIFACT_SPAN)) for _ in range(cnt)]
    cur.finish_exact()
    return out


def encode_std_write_receipts(receipts: list[WriteReceipt]) -> bytes:
    out = bytearray(_STD_WRITE_RECEIPT_HDR.pack(len(receipts), 0))
    for r in receipts:
        if r.written_bytes <= 0:
            raise ValueError("WriteReceipt written_bytes must be positive")
        out.extend(
            _WRITE_RECEIPT.pack(
                r.op_index,
                r.slot_ref.slot,
                r.slot_ref.generation,
                r.target_index,
                r.kind,
                0,
                0,
                r.written_bytes,
            )
        )
    return bytes(out)


def decode_std_write_receipts(buf: bytes | memoryview) -> list[WriteReceipt]:
    cur = _Cursor(buf)
    cnt, r0 = cur.unpack(_STD_WRITE_RECEIPT_HDR)
    if r0 != 0:
        raise ValueError("std.write_receipt non-zero reserved")
    out: list[WriteReceipt] = []
    for _ in range(cnt):
        oidx, sl, sg, tidx, kind, wr0, wr1, wb = cur.unpack(_WRITE_RECEIPT)
        if wr0 != 0 or wr1 != 0 or wb <= 0:
            raise ValueError("invalid std.write_receipt entry")
        out.append(WriteReceipt(oidx, SlotRef(sl, sg), tidx, kind, wb))
    cur.finish_exact()
    return out


__all__ = [
    "AcquireOp",
    "ArtifactKey",
    "ArtifactSpan",
    "AttemptId",
    "AuxCancel",
    "AuxDone",
    "AuxItemResult",
    "AuxSubmit",
    "BufferSlice",
    "CacheEvent",
    "CacheSync",
    "ChainedInput",
    "Continuation",
    "Credit",
    "EXT_ALIGN",
    "EXT_FLAG_REQUIRED",
    "EXT_HDR_BYTES",
    "ExtError",
    "ExtRecord",
    "ExtWriter",
    "GenerationSpec",
    "MapPagesOp",
    "OpStatus",
    "PressureSample",
    "RING_TAG_AUX_CANCEL",
    "RING_TAG_AUX_DONE",
    "RING_TAG_AUX_SUBMIT",
    "RING_TAG_CACHE_EVENT",
    "RING_TAG_CACHE_SYNC",
    "RING_TAG_CREDIT",
    "RING_TAG_PADDING",
    "RING_TAG_PRESSURE",
    "RING_TAG_REQUEST_CANCEL",
    "RING_TAG_REQUEST_DECISION",
    "RING_TAG_REQUEST_DELTA",
    "RING_TAG_REQUEST_END",
    "RING_TAG_REQUEST_START",
    "RING_TAG_STEP_DONE",
    "RING_TAG_STEP_SUBMIT",
    "RING_TAG_TRANSFER_COMMAND",
    "RING_TAG_TRANSFER_RESULT",
    "ReleaseOp",
    "RequestCancel",
    "RequestDecision",
    "RequestDelta",
    "RequestEnd",
    "RequestStart",
    "RequestUsage",
    "RestoreOp",
    "STD_CONSTRAINT_HDR",
    "CUSTOM_CONSTRAINT",
    "CONSTRAINT_PREPARE",
    "COMPILED_CONSTRAINT",
    "PROGRAM_LOCATOR_MAGIC",
    "MAX_LOCAL_LOCATOR",
    "ProgramLocator",
    "StdConstraint",
    "encode_constraint_compile",
    "decode_constraint_compile",
    "encode_std_constraint",
    "decode_std_constraint",
    "STD_CONTROL_GATE_EDGE",
    "STD_CONTROL_GATE_HDR",
    "SaveOp",
    "SaveTarget",
    "ScoreEntry",
    "SlotOp",
    "SlotRef",
    "SnapshotRef",
    "SpanEntry",
    "StepBatch",
    "StepDone",
    "StepMember",
    "StepMemberResult",
    "StepSubmit",
    "TransferCommand",
    "TransferRange",
    "TransferReservation",
    "TransferResult",
    "WriteReceipt",
    "decode_aux_cancel",
    "decode_aux_done",
    "decode_aux_submit",
    "decode_cache_event",
    "decode_cache_sync",
    "decode_continuation",
    "decode_credit",
    "decode_pressure",
    "decode_request_cancel",
    "decode_request_decision",
    "decode_request_delta",
    "decode_request_end",
    "decode_request_start",
    "decode_ring_message",
    "decode_std_artifact_spans",
    "decode_std_min_p",
    "decode_std_penalties",
    "decode_std_write_receipts",
    "decode_step_done",
    "decode_step_submit",
    "decode_transfer_command",
    "decode_transfer_result",
    "encode_aux_cancel",
    "encode_aux_done",
    "encode_aux_submit",
    "encode_cache_event",
    "encode_cache_sync",
    "encode_continuation",
    "encode_credit",
    "encode_pressure",
    "encode_request_cancel",
    "encode_request_decision",
    "encode_request_delta",
    "encode_request_end",
    "encode_request_start",
    "encode_ring_message",
    "encode_std_artifact_spans",
    "encode_std_min_p",
    "encode_std_penalties",
    "encode_std_write_receipts",
    "encode_step_done",
    "encode_step_submit",
    "encode_transfer_command",
    "encode_transfer_result",
    "ext_encoded_record_len",
    "iter_ext_records",
    "validate_disjoint_exhaustive_ranges",
    "validate_ext_container_framing",
]
