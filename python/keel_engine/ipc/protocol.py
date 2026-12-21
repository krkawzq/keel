# SPDX-License-Identifier: Apache-2.0
# Modified from the Apache-2.0 Keel integration. See NOTICE.
"""Control-plane 24-byte LE UDS framing (JSON + SCM_RIGHTS) and engine contract schema."""

from __future__ import annotations

import array
import errno
import hashlib
import json
import os
import select
import socket
import struct
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from typing import Any

from keel_engine.ipc.schema_constants import (
    ACCESS_FLAGS_READ,
    ACCESS_FLAGS_WRITE,
    AUX_ITEM_STATUS_CANCELLED,
    AUX_ITEM_STATUS_EVICTED,
    AUX_ITEM_STATUS_FAILED,
    AUX_ITEM_STATUS_OK,
    CACHE_EVENT_KIND_REMOVE,
    CACHE_EVENT_KIND_RESET,
    CACHE_EVENT_KIND_STORE,
    CACHE_MEDIUM_DEVICE,
    CACHE_MEDIUM_DISK,
    CACHE_MEDIUM_HOST,
    CACHE_SYNC_OP_ACK_SEQUENCE,
    CACHE_SYNC_OP_REQUEST_SNAPSHOT,
    CACHE_SYNC_OP_RESET_FEED,
    CANCEL_REASON_CLIENT_DISCONNECTED,
    CANCEL_REASON_DEADLINE_EXCEEDED,
    CANCEL_REASON_DRAIN,
    CANCEL_REASON_ERROR,
    CANCEL_REASON_PREEMPTED,
    CANCEL_REASON_VALIDATION_STOP,
    CHAIN_RESULT_KIND_DRAFT_PROPOSAL,
    CHAIN_RESULT_KIND_LAST_SAMPLED,
    CHAIN_RESULT_KIND_NONE,
    CORE_SCHEMA_DIGEST,
    CORE_SCHEMA_NAME,
    CTRL_FD_MARKER,
    CTRL_HDR_BYTES,
    CTRL_KIND_REPLY,
    CTRL_KIND_REQUEST,
    CTRL_MAX_BODY_BYTES,
    CTRL_MAX_FDS,
    CTRL_MAX_TOMBSTONES,
    ENGINE_FD_ENV,
    EXEC_MODE_CHUNKED_PREFILL,
    EXEC_MODE_DECODE,
    EXEC_MODE_MIXED,
    EXEC_MODE_PREFILL,
    EXEC_MODE_SPEC_DRAFT,
    EXEC_MODE_SPEC_VERIFY,
    EXECUTION_ROLE_CONSUME,
    EXECUTION_ROLE_GENERATE,
    EXECUTION_ROLE_PRODUCE,
    FAULT_CODE_EXT_MALFORMED,
    FAULT_CODE_SCHEMA_MISMATCH,
    FAULT_DOMAIN_AUX,
    FAULT_DOMAIN_EXECUTION,
    FAULT_DOMAIN_MEMORY,
    FAULT_DOMAIN_NEGOTIATION,
    FAULT_DOMAIN_NONE,
    FAULT_DOMAIN_PROTOCOL,
    FAULT_DOMAIN_SYSTEM,
    FAULT_DOMAIN_TRANSFER,
    FAULT_SCOPE_MEMBER,
    FAULT_SCOPE_NONE,
    FAULT_SCOPE_OPERATION,
    FAULT_SCOPE_RANK,
    FAULT_SCOPE_REGION,
    FAULT_SCOPE_SESSION,
    FAULT_SCOPE_STREAM,
    FAULT_SCOPE_TICKET,
    FAULT_SCOPE_TRANSFER,
    FINISH_REASON_ABORT,
    FINISH_REASON_EOS,
    FINISH_REASON_LENGTH,
    FINISH_REASON_NONE,
    FINISH_REASON_STOP,
    INPUT_SOURCE_CHAINED,
    INPUT_SOURCE_TOKENS,
    MEMBER_FLAGS_DEPENDENT_POS,
    MEMBER_FLAGS_SAMPLE,
    MEMBER_FLAGS_SCORES,
    MEMBER_STATUS_FAULT,
    MEMBER_STATUS_OK,
    MEMBER_STATUS_SKIPPED,
    MUTATION_STATUS_APPLIED,
    MUTATION_STATUS_INDETERMINATE,
    MUTATION_STATUS_NONE,
    MUTATION_STATUS_PARTIAL,
    MUTATION_STATUS_UNAPPLIED,
    OP_STATUS_FAILED,
    OP_STATUS_OK,
    OP_STATUS_SKIPPED,
    PROTOCOL_VERSION,
    REQUEST_OUTCOME_CANCELLED,
    REQUEST_OUTCOME_EOS,
    REQUEST_OUTCOME_ERROR,
    REQUEST_OUTCOME_LENGTH,
    REQUEST_OUTCOME_PRODUCED_CUT,
    REQUEST_OUTCOME_STOP,
    STEP_ACTION_DECODE,
    STEP_ACTION_DRAFT,
    STEP_ACTION_PREFILL,
    STEP_ACTION_VERIFY,
    STORAGE_MODE_BYTE_ARENA_SPANS,
    STORAGE_MODE_FIXED_PAGES,
    THROTTLE_STATE_DRAINING,
    THROTTLE_STATE_HARD,
    THROTTLE_STATE_NORMAL,
    THROTTLE_STATE_SOFT,
    TRANSFER_OP_ABORT,
    TRANSFER_OP_ACTIVATE,
    TRANSFER_OP_EXECUTE,
    TRANSFER_OP_IMPORT,
    TRANSFER_OP_RELEASE,
    TRANSFER_OP_RESERVE_READ,
    TRANSFER_OP_RESERVE_WRITE,
    TRANSFER_STATUS_DECLINED,
    TRANSFER_STATUS_FAILED,
    TRANSFER_STATUS_OK,
    TRANSFER_STATUS_QUARANTINED,
)

# 24-byte LE control header: body_len:u32, kind:u16, flags:u16, rpc_id:u64, fd_count:u16, reserved[6]
WIRE_U64 = struct.Struct("<Q")
WIRE_U32 = struct.Struct("<I")
_CTRL_HDR = struct.Struct("<IHHQH6s")
assert _CTRL_HDR.size == CTRL_HDR_BYTES

_MSG_CMSG_CLOEXEC = getattr(socket, "MSG_CMSG_CLOEXEC", 0x40000000)
_MSG_CTRUNC = getattr(socket, "MSG_CTRUNC", 0x8)
_MSG_NOSIGNAL = getattr(socket, "MSG_NOSIGNAL", 0)
_FD_MARKER_BYTES = bytes([CTRL_FD_MARKER])
_ZERO_6 = b"\x00" * 6

MEMBER_FLAG_SAMPLE = MEMBER_FLAGS_SAMPLE
MEMBER_FLAG_SCORES = MEMBER_FLAGS_SCORES
MEMBER_FLAG_DEPENDENT_POS = MEMBER_FLAGS_DEPENDENT_POS
FAULT_EXT_MALFORMED = FAULT_CODE_EXT_MALFORMED


def close_fds(fds: list[int] | tuple[int, ...]) -> None:
    """Close every file descriptor in `fds`, suppressing OSError."""
    for fd in fds:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class PreparePurpose(str, Enum):
    FRESH = "fresh"
    REATTACH = "reattach"


class Coverage(str, Enum):
    EVERY_PAGE = "every_page"
    BOUNDARY = "boundary"
    HANDOFF = "handoff"


class KvLayout(str, Enum):
    SLOT_MAJOR = "slot_major"
    LAYER_MAJOR = "layer_major"


class CacheStorage(str, Enum):
    FIXED = "fixed"
    SPAN = "span"


class SchedulerOwner(str, Enum):
    REQUEST = "request"
    STEP = "step"


class CacheAuthority(str, Enum):
    PRIVATE = "private"
    LEASED = "leased"
    MANAGED = "managed"


class BackingOwnership(str, Enum):
    INTERNAL = "internal"
    ENGINE_EXPORT = "engine_export"
    NODE_ALLOCATION = "node_allocation"


class RegionHandleKind(str, Enum):
    SHARED_HOST_MEMFD = "shared_host_memfd"
    CUDA_VMM_FD = "cuda_vmm_fd"
    CUDA_LEGACY_IPC = "cuda_legacy_ipc"

    def expected_fd_count(self) -> int:
        if self in (RegionHandleKind.SHARED_HOST_MEMFD, RegionHandleKind.CUDA_VMM_FD):
            return 1
        return 0


class SessionState(str, Enum):
    CONNECTED = "connected"
    SELECTED = "selected"
    PREPARED = "prepared"
    ACTIVE = "active"
    DRAINING = "draining"
    CLOSED = "closed"


class ExecMode(IntEnum):
    PREFILL = EXEC_MODE_PREFILL
    CHUNKED_PREFILL = EXEC_MODE_CHUNKED_PREFILL
    DECODE = EXEC_MODE_DECODE
    MIXED = EXEC_MODE_MIXED
    SPEC_DRAFT = EXEC_MODE_SPEC_DRAFT
    SPEC_VERIFY = EXEC_MODE_SPEC_VERIFY

    def to_json(self) -> str:
        return _EXEC_MODE_TO_JSON[self]

    @classmethod
    def from_json(cls, value: str) -> ExecMode:
        return _JSON_TO_EXEC_MODE[value]

    @classmethod
    def from_wire(cls, value: int) -> ExecMode:
        return cls(value)


_EXEC_MODE_TO_JSON: dict[ExecMode, str] = {
    ExecMode.PREFILL: "prefill",
    ExecMode.CHUNKED_PREFILL: "chunked_prefill",
    ExecMode.DECODE: "decode",
    ExecMode.MIXED: "mixed",
    ExecMode.SPEC_DRAFT: "spec_draft",
    ExecMode.SPEC_VERIFY: "spec_verify",
}
_JSON_TO_EXEC_MODE: dict[str, ExecMode] = {v: k for k, v in _EXEC_MODE_TO_JSON.items()}


class ExecutionRole(IntEnum):
    GENERATE = EXECUTION_ROLE_GENERATE
    PRODUCE = EXECUTION_ROLE_PRODUCE
    CONSUME = EXECUTION_ROLE_CONSUME

    def to_json(self) -> str:
        return self.name.lower()

    @classmethod
    def from_json(cls, value: str) -> ExecutionRole:
        return cls[value.upper()]


class StorageMode(IntEnum):
    FIXED_PAGES = STORAGE_MODE_FIXED_PAGES
    BYTE_ARENA_SPANS = STORAGE_MODE_BYTE_ARENA_SPANS


class StepAction(IntEnum):
    PREFILL = STEP_ACTION_PREFILL
    DECODE = STEP_ACTION_DECODE
    DRAFT = STEP_ACTION_DRAFT
    VERIFY = STEP_ACTION_VERIFY


class InputSource(IntEnum):
    TOKENS = INPUT_SOURCE_TOKENS
    CHAINED = INPUT_SOURCE_CHAINED


class ChainResultKind(IntEnum):
    NONE = CHAIN_RESULT_KIND_NONE
    LAST_SAMPLED = CHAIN_RESULT_KIND_LAST_SAMPLED
    DRAFT_PROPOSAL = CHAIN_RESULT_KIND_DRAFT_PROPOSAL


class OpStatusKind(IntEnum):
    OK = OP_STATUS_OK
    FAILED = OP_STATUS_FAILED
    SKIPPED = OP_STATUS_SKIPPED


class MemberStatus(IntEnum):
    OK = MEMBER_STATUS_OK
    FAULT = MEMBER_STATUS_FAULT
    SKIPPED = MEMBER_STATUS_SKIPPED


class FinishReason(IntEnum):
    NONE = FINISH_REASON_NONE
    EOS = FINISH_REASON_EOS
    STOP = FINISH_REASON_STOP
    LENGTH = FINISH_REASON_LENGTH
    ABORT = FINISH_REASON_ABORT


class RequestOutcome(IntEnum):
    EOS = REQUEST_OUTCOME_EOS
    STOP = REQUEST_OUTCOME_STOP
    LENGTH = REQUEST_OUTCOME_LENGTH
    CANCELLED = REQUEST_OUTCOME_CANCELLED
    ERROR = REQUEST_OUTCOME_ERROR
    PRODUCED_CUT = REQUEST_OUTCOME_PRODUCED_CUT


class CancelReason(IntEnum):
    CLIENT_DISCONNECTED = CANCEL_REASON_CLIENT_DISCONNECTED
    DEADLINE_EXCEEDED = CANCEL_REASON_DEADLINE_EXCEEDED
    PREEMPTED = CANCEL_REASON_PREEMPTED
    VALIDATION_STOP = CANCEL_REASON_VALIDATION_STOP
    DRAIN = CANCEL_REASON_DRAIN
    ERROR = CANCEL_REASON_ERROR


class AuxItemStatus(IntEnum):
    OK = AUX_ITEM_STATUS_OK
    FAILED = AUX_ITEM_STATUS_FAILED
    CANCELLED = AUX_ITEM_STATUS_CANCELLED
    EVICTED = AUX_ITEM_STATUS_EVICTED


class TransferOp(IntEnum):
    RESERVE_READ = TRANSFER_OP_RESERVE_READ
    RESERVE_WRITE = TRANSFER_OP_RESERVE_WRITE
    EXECUTE = TRANSFER_OP_EXECUTE
    IMPORT = TRANSFER_OP_IMPORT
    ACTIVATE = TRANSFER_OP_ACTIVATE
    RELEASE = TRANSFER_OP_RELEASE
    ABORT = TRANSFER_OP_ABORT


class TransferStatus(IntEnum):
    OK = TRANSFER_STATUS_OK
    DECLINED = TRANSFER_STATUS_DECLINED
    FAILED = TRANSFER_STATUS_FAILED
    QUARANTINED = TRANSFER_STATUS_QUARANTINED


class CacheSyncOp(IntEnum):
    REQUEST_SNAPSHOT = CACHE_SYNC_OP_REQUEST_SNAPSHOT
    ACK_SEQUENCE = CACHE_SYNC_OP_ACK_SEQUENCE
    RESET_FEED = CACHE_SYNC_OP_RESET_FEED


class CacheEventKind(IntEnum):
    STORE = CACHE_EVENT_KIND_STORE
    REMOVE = CACHE_EVENT_KIND_REMOVE
    RESET = CACHE_EVENT_KIND_RESET


class CacheMedium(IntEnum):
    DEVICE = CACHE_MEDIUM_DEVICE
    HOST = CACHE_MEDIUM_HOST
    DISK = CACHE_MEDIUM_DISK


class ThrottleState(IntEnum):
    NORMAL = THROTTLE_STATE_NORMAL
    SOFT = THROTTLE_STATE_SOFT
    HARD = THROTTLE_STATE_HARD
    DRAINING = THROTTLE_STATE_DRAINING


class FaultDomain(IntEnum):
    NONE = FAULT_DOMAIN_NONE
    PROTOCOL = FAULT_DOMAIN_PROTOCOL
    NEGOTIATION = FAULT_DOMAIN_NEGOTIATION
    MEMORY = FAULT_DOMAIN_MEMORY
    EXECUTION = FAULT_DOMAIN_EXECUTION
    TRANSFER = FAULT_DOMAIN_TRANSFER
    AUX = FAULT_DOMAIN_AUX
    SYSTEM = FAULT_DOMAIN_SYSTEM

    def to_json(self) -> str:
        return self.name.lower()

    @classmethod
    def from_json(cls, value: str) -> FaultDomain:
        return cls[value.upper()]


class FaultScope(IntEnum):
    NONE = FAULT_SCOPE_NONE
    OPERATION = FAULT_SCOPE_OPERATION
    MEMBER = FAULT_SCOPE_MEMBER
    STREAM = FAULT_SCOPE_STREAM
    TICKET = FAULT_SCOPE_TICKET
    TRANSFER = FAULT_SCOPE_TRANSFER
    REGION = FAULT_SCOPE_REGION
    RANK = FAULT_SCOPE_RANK
    SESSION = FAULT_SCOPE_SESSION

    def to_json(self) -> str:
        return self.name.lower()

    @classmethod
    def from_json(cls, value: str) -> FaultScope:
        return cls[value.upper()]


class MutationStatus(IntEnum):
    NONE = MUTATION_STATUS_NONE
    UNAPPLIED = MUTATION_STATUS_UNAPPLIED
    PARTIAL = MUTATION_STATUS_PARTIAL
    APPLIED = MUTATION_STATUS_APPLIED
    INDETERMINATE = MUTATION_STATUS_INDETERMINATE

    def to_json(self) -> str:
        return self.name.lower()

    @classmethod
    def from_json(cls, value: str) -> MutationStatus:
        return cls[value.upper()]


# ---------------------------------------------------------------------------
# Contract Dataclasses & Validators
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AccessRights:
    read: bool
    write: bool

    def is_valid(self) -> bool:
        return self.read or self.write

    def to_wire(self) -> int:
        return (ACCESS_FLAGS_READ if self.read else 0) | (
            ACCESS_FLAGS_WRITE if self.write else 0
        )

    @classmethod
    def from_wire(cls, v: int) -> AccessRights:
        if v == 0 or (v & ~(ACCESS_FLAGS_READ | ACCESS_FLAGS_WRITE)) != 0:
            raise ValueError(f"invalid access flags {v:#x}")
        return cls(read=bool(v & ACCESS_FLAGS_READ), write=bool(v & ACCESS_FLAGS_WRITE))

    def to_dict(self) -> dict[str, bool]:
        return {"read": self.read, "write": self.write}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AccessRights:
        return cls(read=bool(d["read"]), write=bool(d["write"]))


@dataclass(frozen=True, slots=True)
class StructuredFailure:
    domain: FaultDomain
    code: int
    scope: FaultScope
    retryable: bool
    mutation_status: MutationStatus
    detail: str
    rank: int | None = None
    op_index: int | None = None
    stream_id: int | None = None
    ticket: int | None = None
    transfer_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "domain": self.domain.to_json(),
            "code": self.code,
            "scope": self.scope.to_json(),
            "retryable": self.retryable,
            "mutation_status": self.mutation_status.to_json(),
            "detail": self.detail[:1024],
        }
        if self.rank is not None:
            out["rank"] = self.rank
        if self.op_index is not None:
            out["op_index"] = self.op_index
        if self.stream_id is not None:
            out["stream_id"] = self.stream_id
        if self.ticket is not None:
            out["ticket"] = self.ticket
        if self.transfer_id is not None:
            out["transfer_id"] = self.transfer_id
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StructuredFailure:
        return cls(
            domain=FaultDomain.from_json(d["domain"]),
            code=int(d["code"]),
            scope=FaultScope.from_json(d["scope"]),
            retryable=bool(d["retryable"]),
            mutation_status=MutationStatus.from_json(d["mutation_status"]),
            detail=str(d["detail"]),
            rank=int(d["rank"]) if d.get("rank") is not None else None,
            op_index=int(d["op_index"]) if d.get("op_index") is not None else None,
            stream_id=int(d["stream_id"]) if d.get("stream_id") is not None else None,
            ticket=int(d["ticket"]) if d.get("ticket") is not None else None,
            transfer_id=int(d["transfer_id"])
            if d.get("transfer_id") is not None
            else None,
        )


@dataclass(frozen=True, slots=True)
class PartSpec:
    offset: int
    len: int

    def to_dict(self) -> dict[str, int]:
        return {"offset": self.offset, "len": self.len}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PartSpec:
        return cls(offset=int(d["offset"]), len=int(d["len"]))


@dataclass(frozen=True, slots=True)
class PartPlacement:
    base: int
    stride: int
    len: int

    def to_dict(self) -> dict[str, int]:
        return {"base": self.base, "stride": self.stride, "len": self.len}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PartPlacement:
        return cls(base=int(d["base"]), stride=int(d["stride"]), len=int(d["len"]))


@dataclass(frozen=True, slots=True)
class StepShape:
    mode: ExecMode
    member_count: int
    token_rows: int
    context_class: int
    spec_width: int = 0
    variant: int = 0

    def validate_verify_width(self, width: int | None) -> None:
        if width is not None and (
            self.mode != ExecMode.SPEC_VERIFY
            or not 2 <= width <= min(65535, self.spec_width + 1)
        ):
            raise ValueError("invalid verify width")

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode.to_json(),
            "member_count": self.member_count,
            "token_rows": self.token_rows,
            "context_class": self.context_class,
            "spec_width": self.spec_width,
            "variant": self.variant,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StepShape:
        if (
            not isinstance(d, dict)
            or not isinstance(d.get("mode"), str)
            or d["mode"] not in _JSON_TO_EXEC_MODE
        ):
            raise ValueError("invalid step shape mode")
        for name, bits in (
            ("member_count", 32),
            ("token_rows", 32),
            ("context_class", 64),
            ("spec_width", 16),
            ("variant", 32),
        ):
            value = d.get(name)
            if type(value) is not int or not 0 <= value < 1 << bits:
                raise ValueError(f"invalid step shape {name}")
        return cls(
            mode=ExecMode.from_json(d["mode"]),
            member_count=d["member_count"],
            token_rows=d["token_rows"],
            context_class=d["context_class"],
            spec_width=d["spec_width"],
            variant=d["variant"],
        )


@dataclass(frozen=True, slots=True)
class RegionBacking:
    type: str  # "shared_host_memfd" | "cuda_device"
    len: int | None = None
    numa: int | None = None
    desc_hex: str | None = None
    handle_kind: RegionHandleKind | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.type == "shared_host_memfd":
            out: dict[str, Any] = {"type": "shared_host_memfd", "len": self.len}
            if self.numa is not None:
                out["numa"] = self.numa
            return out
        return {
            "type": "cuda_device",
            "desc_hex": self.desc_hex,
            "handle_kind": self.handle_kind.value
            if self.handle_kind is not None
            else "",
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RegionBacking:
        ty = str(d["type"])
        if ty == "shared_host_memfd":
            return cls(
                type=ty,
                len=int(d["len"]),
                numa=int(d["numa"]) if d.get("numa") is not None else None,
            )
        if ty == "cuda_device":
            return cls(
                type=ty,
                desc_hex=str(d["desc_hex"]),
                handle_kind=RegionHandleKind(d["handle_kind"]),
            )
        raise ValueError(f"unknown RegionBacking type: {ty!r}")


@dataclass(frozen=True)
class PlaneSpan:
    va_offset: int
    base_len: int
    ext_len: int


@dataclass(frozen=True)
class SegmentedRegionSpec:
    base_slots: int
    total_slots: int
    granularity: int
    ext_initially_mapped: bool
    planes: list[PlaneSpan]
    base_alloc_len: int
    ext_alloc_len: int

    def expected_fd_count(self) -> int:
        return len(self.planes) * (2 if self.ext_initially_mapped else 1)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SegmentedRegionSpec:
        try:
            return cls(**{**d, "planes": [PlaneSpan(**x) for x in d["planes"]]})
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid segmented region") from exc

    def validate(self, binding: RegionBinding) -> None:
        g = self.granularity
        sizes = (
            self.base_slots,
            self.total_slots,
            g,
            self.base_alloc_len,
            self.ext_alloc_len,
            binding.backing_extent,
        )
        if (
            binding.handle_kind != RegionHandleKind.CUDA_VMM_FD
            or binding.backing.type != "cuda_device"
            or binding.backing.handle_kind != binding.handle_kind
            or binding.storage != CacheStorage.FIXED
            or binding.offset != 0
            or type(self.ext_initially_mapped) is not bool
            or any(type(n) is not int or not 0 < n < 1 << 64 for n in sizes)
            or not self.base_slots < self.total_slots == binding.slot_count < 1 << 32
            or g & (g - 1)
            or binding.backing_extent % g
            or not self.planes
        ):
            raise ValueError("invalid segmented KV geometry")
        for plane in self.planes:
            if (
                any(
                    type(n) is not int or n < 0 or n % g
                    for n in (plane.va_offset, plane.base_len, plane.ext_len)
                )
                or not plane.base_len
                or not plane.ext_len
            ):
                raise ValueError("invalid segmented plane alignment")
        if (
            sum(p.base_len for p in self.planes) != self.base_alloc_len
            or sum(p.ext_len for p in self.planes) != self.ext_alloc_len
        ):
            raise ValueError("segmented allocation length mismatch")
        end = 0
        for plane in sorted(self.planes, key=lambda p: p.va_offset):
            if plane.va_offset < end:
                raise ValueError("overlapping segmented planes")
            end = plane.va_offset + plane.base_len + plane.ext_len
        if end > binding.backing_extent:
            raise ValueError("segmented plane exceeds reservation")
        for part in binding.placements:
            if not any(
                p.va_offset <= part.base
                and part.base - p.va_offset + part.len <= part.stride
                and self.base_slots * part.stride == p.base_len
                and (self.total_slots - self.base_slots) * part.stride == p.ext_len
                for p in self.planes
            ):
                raise ValueError("KV placement crosses segmented boundary")


@dataclass(frozen=True)
class RegionBinding:
    region_id: int
    region_gen: int
    allocation_id: int
    view_id: int
    rank: int
    kind: int
    coverage: Coverage
    part_ids: list[str]
    dtype: str
    packing: str
    slot_count: int
    backing_extent: int
    offset: int
    placements: list[PartPlacement]
    access: AccessRights
    alignment: int
    handle_kind: RegionHandleKind
    backing: RegionBacking
    storage: CacheStorage = CacheStorage.FIXED
    gpu_uuid: list[int] | None = None
    sharding: dict[str, Any] = field(default_factory=dict)
    segmented: SegmentedRegionSpec | None = None

    def expected_fd_count(self) -> int:
        if self.segmented is not None:
            return self.segmented.expected_fd_count()
        return self.handle_kind.expected_fd_count()

    def validate(self) -> None:
        if self.segmented is not None:
            self.segmented.validate(self)
        if self.region_gen <= 0:
            raise ValueError("RegionBinding region_gen must be positive")
        if self.backing_extent <= 0:
            raise ValueError("RegionBinding backing_extent must be positive")
        if self.alignment <= 0 or (self.alignment & (self.alignment - 1)) != 0:
            raise ValueError("RegionBinding alignment must be a power of two")
        if not self.access.is_valid():
            raise ValueError("RegionBinding access rights must grant read and/or write")
        if not self.placements or len(self.part_ids) != len(self.placements):
            raise ValueError(
                "RegionBinding requires matching non-empty part_ids and placements"
            )
        if self.offset < 0 or self.offset > self.backing_extent:
            raise ValueError("RegionBinding offset out of bounds")
        spans: list[tuple[int, int, int, int]] = []
        for idx, p in enumerate(self.placements):
            if p.len <= 0 or p.base < 0 or p.stride < 0:
                raise ValueError(f"RegionBinding invalid placement[{idx}]")
            if p.base % self.alignment != 0:
                raise ValueError(f"RegionBinding placement[{idx}] base unaligned")
            if self.slot_count > 1 and p.stride < p.len:
                raise ValueError(f"RegionBinding placement[{idx}] stride < len")
            if self.slot_count > 0:
                first_start = self.offset + p.base
                last_end = first_start + (self.slot_count - 1) * p.stride + p.len
                if last_end > self.backing_extent:
                    raise ValueError(
                        f"RegionBinding placement[{idx}] last byte {last_end} > backing_extent {self.backing_extent}"
                    )
                spans.append((first_start, last_end, p.stride, p.len))
        for i in range(len(spans)):
            for j in range(i + 1, len(spans)):
                if _placement_ranges_overlap(
                    self.slot_count,
                    spans[i][0],
                    spans[i][2],
                    spans[i][3],
                    spans[j][0],
                    spans[j][2],
                    spans[j][3],
                ):
                    raise ValueError(f"RegionBinding placements[{i}] and [{j}] overlap")

    def bounding_interval(self) -> tuple[int, int] | None:
        if self.slot_count == 0 or not self.placements:
            return None
        starts = [self.offset + p.base for p in self.placements]
        ends = [
            self.offset + p.base + (self.slot_count - 1) * p.stride + p.len
            for p in self.placements
        ]
        return min(starts), max(ends)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "region_id": self.region_id,
            "region_gen": self.region_gen,
            "allocation_id": self.allocation_id,
            "view_id": self.view_id,
            "rank": self.rank,
            "kind": self.kind,
            "coverage": self.coverage.value,
            "storage": self.storage.value,
            "part_ids": list(self.part_ids),
            "dtype": self.dtype,
            "packing": self.packing,
            "slot_count": self.slot_count,
            "backing_extent": self.backing_extent,
            "offset": self.offset,
            "placements": [p.to_dict() for p in self.placements],
            "access": self.access.to_dict(),
            "alignment": self.alignment,
            "handle_kind": self.handle_kind.value,
            "backing": self.backing.to_dict(),
        }
        if self.gpu_uuid is not None:
            out["gpu_uuid"] = list(self.gpu_uuid)
        if self.sharding:
            out["sharding"] = self.sharding
        if self.segmented is not None:
            out["segmented"] = asdict(self.segmented)
        return out

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> RegionBinding:
        obj = cls(
            region_id=int(d["region_id"]),
            region_gen=int(d["region_gen"]),
            allocation_id=int(d["allocation_id"]),
            view_id=int(d["view_id"]),
            rank=int(d["rank"]),
            gpu_uuid=list(d["gpu_uuid"]) if d.get("gpu_uuid") is not None else None,
            kind=int(d["kind"]),
            coverage=Coverage(d["coverage"]),
            storage=CacheStorage(d.get("storage", CacheStorage.FIXED.value)),
            part_ids=[str(x) for x in d["part_ids"]],
            dtype=str(d["dtype"]),
            packing=str(d["packing"]),
            slot_count=int(d["slot_count"]),
            backing_extent=int(d["backing_extent"]),
            offset=int(d["offset"]),
            placements=[PartPlacement.from_dict(p) for p in d["placements"]],
            access=AccessRights.from_dict(d["access"]),
            alignment=int(d["alignment"]),
            handle_kind=RegionHandleKind(d["handle_kind"]),
            backing=RegionBacking.from_dict(d["backing"]),
            sharding=dict(d.get("sharding", {})),
            segmented=SegmentedRegionSpec.from_dict(d["segmented"])
            if d.get("segmented") is not None
            else None,
        )
        obj.validate()
        return obj


def binding_sharding(schema: dict[str, Any]) -> dict[str, Any]:
    """Project the advertised state layout onto the physical binding."""
    defaults = {"layout": "", "routes": [], "rank_groups": [], "replicated": False}
    return {
        k: schema[k]
        for k, default in defaults.items()
        if schema.get(k, default) != default
    }


def _placement_ranges_overlap(
    slots: int,
    start_a: int,
    stride_a: int,
    len_a: int,
    start_b: int,
    stride_b: int,
    len_b: int,
) -> bool:
    if slots == 0:
        return False
    end_a = start_a + (slots - 1) * stride_a + len_a
    end_b = start_b + (slots - 1) * stride_b + len_b
    if end_a <= start_b or end_b <= start_a:
        return False
    if stride_a == stride_b and stride_a > 0:
        # The later plane can start any number of slots into the first.
        early, late = (len_a, len_b) if start_a <= start_b else (len_b, len_a)
        slot, offset = divmod(abs(start_a - start_b), stride_a)
        return (slot < slots and offset < early) or (
            slot < slots - 1 and stride_a - offset < late
        )
    return True


def validate_non_overlapping_views(bindings: list[RegionBinding]) -> None:
    by_alloc: dict[tuple[int, int], list[RegionBinding]] = {}
    for b in bindings:
        b.validate()
        by_alloc.setdefault((b.allocation_id, b.rank), []).append(b)
    for (alloc_id, rank), group in by_alloc.items():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if not a.access.write and not b.access.write:
                    continue
                ia, ib = a.bounding_interval(), b.bounding_interval()
                if (
                    ia is not None
                    and ib is not None
                    and ia[0] < ib[1]
                    and ib[0] < ia[1]
                ):
                    raise ValueError(
                        f"overlapping writable views {a.view_id} and {b.view_id} "
                        f"on allocation {alloc_id} rank {rank}"
                    )


def validate_legal_combination(
    owner: SchedulerOwner,
    cache: CacheAuthority,
    backing: BackingOwnership,
    movement_kind: str,
    connector_name: str = "",
) -> None:
    """Enforce the exact legal combination table from docs/architecture/engine-contract.md."""
    ok = False
    if (
        owner == SchedulerOwner.REQUEST
        and cache == CacheAuthority.PRIVATE
        and backing == BackingOwnership.INTERNAL
    ):
        ok = movement_kind == "none"
    elif (
        owner == SchedulerOwner.REQUEST
        and cache == CacheAuthority.LEASED
        and backing == BackingOwnership.INTERNAL
    ):
        ok = movement_kind == "native_connector" and bool(connector_name)
    elif (
        owner == SchedulerOwner.REQUEST
        and cache == CacheAuthority.LEASED
        and backing == BackingOwnership.ENGINE_EXPORT
    ):
        ok = movement_kind == "fabric"
    elif (
        owner == SchedulerOwner.STEP
        and cache == CacheAuthority.MANAGED
        and backing
        in (BackingOwnership.NODE_ALLOCATION, BackingOwnership.ENGINE_EXPORT)
    ):
        ok = movement_kind in ("none", "fabric")
    if not ok:
        raise ValueError(
            f"illegal engine contract combination: ({owner.value}, {cache.value}, {backing.value}, {movement_kind})"
        )


@dataclass(frozen=True, slots=True)
class AuxBufferAttach:
    buffer_id: int
    generation: int
    purpose: str
    byte_len: int
    access: AccessRights

    def to_dict(self) -> dict[str, Any]:
        return {
            "buffer_id": self.buffer_id,
            "generation": self.generation,
            "purpose": self.purpose,
            "byte_len": self.byte_len,
            "access": self.access.to_dict(),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> AuxBufferAttach:
        return cls(
            buffer_id=int(d["buffer_id"]),
            generation=int(d["generation"]),
            purpose=str(d["purpose"]),
            byte_len=int(d["byte_len"]),
            access=AccessRights.from_dict(d["access"]),
        )


def wire_equal(a: Any, b: Any) -> bool:
    """Compare typed JSON values, including the distinction between bool and int."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(wire_equal(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return len(a) == len(b) and all(wire_equal(x, y) for x, y in zip(a, b))
    return a == b


def validate_plan_id(plan_id: int) -> None:
    if type(plan_id) is not int or not 0 < plan_id < 1 << 64:
        raise ValueError("invalid plan id")


def validate_selected(selected: dict, plan_id: int, plan: dict) -> None:
    """Validate a Selected body against the ordered bindings of a validated plan."""
    validate_plan_id(plan_id)
    table = [
        dict(
            schema_id=i,
            descriptor={"control_mutating": False, "control_fd_arity": [0, 0], **d},
        )
        for i, d in enumerate(plan["extensions"], 1)
    ]
    if (
        not wire_equal(selected.get("plan_id"), plan_id)
        or not wire_equal(selected.get("effective_limits"), plan["limits"])
        or not wire_equal(selected.get("extension_table"), table)
    ):
        raise ValueError("selected receipt differs from plan")


def compute_schema_digest(schema_bytes: bytes) -> str:
    return hashlib.sha256(schema_bytes).hexdigest()


# ---------------------------------------------------------------------------
# 24-byte LE Control Plane Framing, Bounded Incremental Reader, & ControlMux
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ControlHeader:
    body_len: int
    kind: int
    flags: int
    rpc_id: int
    fd_count: int

    def encode(self) -> bytes:
        return _CTRL_HDR.pack(
            self.body_len,
            self.kind,
            self.flags,
            self.rpc_id,
            self.fd_count,
            _ZERO_6,
        )

    @classmethod
    def decode(cls, raw: bytes | memoryview, expected_kind: int) -> ControlHeader:
        if len(raw) != CTRL_HDR_BYTES:
            raise ValueError(f"control header must be {CTRL_HDR_BYTES} bytes")
        body_len, kind, flags, rpc_id, fd_count, reserved = _CTRL_HDR.unpack(raw)
        if reserved != _ZERO_6:
            raise ValueError("control header has non-zero reserved bytes")
        if kind != expected_kind or flags != 0 or rpc_id == 0:
            raise ValueError(
                f"invalid control header (kind={kind}, expected={expected_kind}, flags={flags:#x}, rpc_id={rpc_id})"
            )
        if body_len > CTRL_MAX_BODY_BYTES or fd_count > CTRL_MAX_FDS:
            raise ValueError(
                f"control header exceeds limits (body_len={body_len}, fd_count={fd_count})"
            )
        return cls(
            body_len=body_len,
            kind=kind,
            flags=flags,
            rpc_id=rpc_id,
            fd_count=fd_count,
        )


def _wait_poll(sock: socket.socket, events: int, deadline: float) -> None:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError("engine control deadline")
        poller = select.poll()
        poller.register(sock.fileno(), events)
        timeout_ms = min(int(remaining * 1000.0) + 1, 2**31 - 1)
        try:
            ready = poller.poll(timeout_ms)
        except InterruptedError:
            continue
        if ready:
            return


def _write_all(sock: socket.socket, data: bytes | memoryview, deadline: float) -> None:
    mv = memoryview(data)
    sent = 0
    total = len(mv)
    while sent < total:
        try:
            n = sock.send(mv[sent:], _MSG_NOSIGNAL)
        except BlockingIOError:
            _wait_poll(sock, select.POLLOUT, deadline)
            continue
        except InterruptedError:
            continue
        if n == 0:
            raise BrokenPipeError("engine control socket closed while writing")
        sent += n


def _recvmsg_cloexec(
    sock: socket.socket, max_bytes: int
) -> tuple[bytes, list[int], bool]:
    """Receive bytes + SCM_RIGHTS with MSG_CMSG_CLOEXEC; caller owns all returned FDs."""
    cmsg_space = socket.CMSG_SPACE((CTRL_MAX_FDS + 16) * array.array("i").itemsize)
    data, ancdata, msg_flags, _addr = sock.recvmsg(
        max_bytes, cmsg_space, _MSG_CMSG_CLOEXEC
    )
    fds: list[int] = []
    for cmsg_level, cmsg_type, cmsg_data in ancdata:
        if cmsg_level == socket.SOL_SOCKET and cmsg_type == socket.SCM_RIGHTS:
            arr = array.array("i")
            usable = len(cmsg_data) - (len(cmsg_data) % arr.itemsize)
            arr.frombytes(cmsg_data[:usable])
            fds.extend(arr)
    truncated = bool(msg_flags & _MSG_CTRUNC)
    return data, fds, truncated


def send_frame(
    sock: socket.socket,
    kind: int,
    rpc_id: int,
    msg: dict[str, Any],
    fds: list[int] | tuple[int, ...] = (),
    timeout: float = 60.0,
) -> None:
    """Send one 24-byte LE header + UTF-8 JSON body + optional 0x66 SCM_RIGHTS marker."""
    if rpc_id <= 0:
        raise ValueError("rpc_id must be positive")
    if len(fds) > CTRL_MAX_FDS:
        raise ValueError(f"fd_count {len(fds)} exceeds CTRL_MAX_FDS ({CTRL_MAX_FDS})")
    body = json.dumps(msg, separators=(",", ":")).encode("utf-8")
    if len(body) > CTRL_MAX_BODY_BYTES:
        raise ValueError("control frame body exceeds 4 MiB cap")
    hdr = ControlHeader(
        body_len=len(body),
        kind=kind,
        flags=0,
        rpc_id=rpc_id,
        fd_count=len(fds),
    ).encode()
    deadline = time.monotonic() + timeout
    _write_all(sock, hdr, deadline)
    if body:
        _write_all(sock, body, deadline)
    if fds:
        cmsg = (socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds).tobytes())
        while True:
            try:
                n = sock.sendmsg([_FD_MARKER_BYTES], [cmsg], _MSG_NOSIGNAL)
                if n != 1:
                    raise BrokenPipeError("short sendmsg for SCM_RIGHTS marker")
                break
            except BlockingIOError:
                _wait_poll(sock, select.POLLOUT, deadline)
            except InterruptedError:
                continue


class ControlFrameReader:
    """Bounded incremental control frame reader with zero-FD-leak error handling."""

    def __init__(self, expected_kind: int) -> None:
        self._expected_kind = expected_kind
        self._phase = "header"
        self._hdr_buf = bytearray()
        self._header: ControlHeader | None = None
        self._body_buf = bytearray()

    @property
    def is_mid_frame(self) -> bool:
        return self._phase != "header" or len(self._hdr_buf) > 0

    def _reset(self) -> None:
        self._phase = "header"
        self._hdr_buf.clear()
        self._header = None
        self._body_buf.clear()

    def try_read_raw(
        self, sock: socket.socket
    ) -> tuple[ControlHeader, bytes, list[int]] | None:
        while True:
            if self._phase == "header":
                need = CTRL_HDR_BYTES - len(self._hdr_buf)
                try:
                    chunk, fds, ctrunc = _recvmsg_cloexec(sock, need)
                except BlockingIOError:
                    return None
                except InterruptedError:
                    continue
                if not chunk:
                    close_fds(fds)
                    raise EOFError("engine control socket disconnected")
                if fds or ctrunc:
                    close_fds(fds)
                    self._reset()
                    raise ValueError(
                        "unexpected file descriptors attached to control header"
                    )
                self._hdr_buf.extend(chunk)
                if len(self._hdr_buf) == CTRL_HDR_BYTES:
                    try:
                        hdr = ControlHeader.decode(self._hdr_buf, self._expected_kind)
                    except Exception:
                        self._reset()
                        raise
                    self._header = hdr
                    self._body_buf.clear()
                    if hdr.body_len == 0:
                        if hdr.fd_count == 0:
                            self._reset()
                            return hdr, b"", []
                        self._phase = "fd_marker"
                    else:
                        self._phase = "body"
            elif self._phase == "body":
                assert self._header is not None
                need = self._header.body_len - len(self._body_buf)
                try:
                    chunk, fds, ctrunc = _recvmsg_cloexec(sock, need)
                except BlockingIOError:
                    return None
                except InterruptedError:
                    continue
                if not chunk:
                    close_fds(fds)
                    self._reset()
                    raise EOFError("engine control socket disconnected mid-body")
                if fds or ctrunc:
                    close_fds(fds)
                    self._reset()
                    raise ValueError(
                        "unexpected file descriptors attached to control body"
                    )
                self._body_buf.extend(chunk)
                if len(self._body_buf) == self._header.body_len:
                    hdr = self._header
                    body = bytes(self._body_buf)
                    if hdr.fd_count == 0:
                        self._reset()
                        return hdr, body, []
                    self._phase = "fd_marker"
            else:  # fd_marker
                assert self._header is not None
                try:
                    mark, fds, ctrunc = _recvmsg_cloexec(sock, 1)
                except BlockingIOError:
                    return None
                except InterruptedError:
                    continue
                hdr = self._header
                body = bytes(self._body_buf)
                self._reset()
                if not mark:
                    close_fds(fds)
                    raise EOFError(
                        "engine control socket disconnected before FD marker"
                    )
                if ctrunc:
                    close_fds(fds)
                    raise ValueError(
                        "SCM_RIGHTS descriptor list truncated (MSG_CTRUNC)"
                    )
                if len(mark) != 1 or mark[0] != CTRL_FD_MARKER:
                    close_fds(fds)
                    raise ValueError(f"invalid SCM_RIGHTS marker byte {mark[0]:#x}")
                if len(fds) != hdr.fd_count:
                    got = len(fds)
                    close_fds(fds)
                    raise ValueError(
                        f"control frame FD count mismatch: header declared {hdr.fd_count}, received {got}"
                    )
                return hdr, body, fds

    def recv_frame(
        self, sock: socket.socket, timeout: float = 60.0
    ) -> tuple[int, dict[str, Any], list[int]]:
        deadline = time.monotonic() + timeout
        while True:
            raw = self.try_read_raw(sock)
            if raw is not None:
                hdr, body, fds = raw
                try:
                    parsed = json.loads(body.decode("utf-8"))
                except Exception as exc:
                    close_fds(fds)
                    raise ValueError(f"invalid control JSON: {exc}") from exc
                return hdr.rpc_id, parsed, fds
            _wait_poll(sock, select.POLLIN, deadline)


class ProbeTimedOutError(TimeoutError):
    def __init__(self, rpc_id: int) -> None:
        super().__init__(
            f"read-only probe rpc_id={rpc_id} timed out (tombstone recorded)"
        )
        self.rpc_id = rpc_id


class SessionFatalError(RuntimeError):
    """Unrecoverable control-plane error requiring session closure / fencing."""


class ControlMux:
    """Client-side rpc_id correlator with serialized mutations and bounded probe tombstones."""

    def __init__(self) -> None:
        self._closed = False
        self._next_rpc_id = 1
        self._reader = ControlFrameReader(CTRL_KIND_REPLY)
        self._active_mutation: int | None = None
        self._pending_probes: set[int] = set()
        self._tombstones: deque[int] = deque()
        self._ready: dict[int, tuple[dict[str, Any], list[int]]] = {}

    @property
    def tombstone_count(self) -> int:
        return len(self._tombstones)

    def send_request(
        self,
        sock: socket.socket,
        msg: dict[str, Any],
        fds: list[int] | tuple[int, ...] = (),
        *,
        read_only: bool = False,
        timeout: float = 60.0,
    ) -> int:
        if self._closed:
            raise SessionFatalError("control mux closed")
        if not read_only and self._active_mutation is not None:
            self.close()
            raise SessionFatalError("concurrent mutating control RPC prohibited")
        rpc_id = self._next_rpc_id
        self._next_rpc_id += 1
        try:
            send_frame(sock, CTRL_KIND_REQUEST, rpc_id, msg, fds, timeout=timeout)
        except Exception as exc:
            self.close()
            raise SessionFatalError(str(exc)) from exc
        if read_only:
            self._pending_probes.add(rpc_id)
        else:
            self._active_mutation = rpc_id
        return rpc_id

    def close(self) -> None:
        """Release reply descriptors whose ownership has not reached a caller."""
        self._closed = True
        self._pending_probes.clear()
        self._active_mutation = None
        self._tombstones.clear()
        while self._ready:
            _, (_, fds) = self._ready.popitem()
            close_fds(fds)

    def _read_one(self, sock: socket.socket) -> bool:
        try:
            raw = self._reader.try_read_raw(sock)
        except Exception as exc:
            raise SessionFatalError(str(exc)) from exc
        if raw is None:
            return False
        hdr, body, fds = raw
        rpc_id = hdr.rpc_id
        if rpc_id in self._tombstones:
            self._tombstones.remove(rpc_id)
            close_fds(fds)
            return True
        if rpc_id in self._ready:
            close_fds(fds)
            raise SessionFatalError(f"duplicate control reply for rpc_id {rpc_id}")
        if rpc_id != self._active_mutation and rpc_id not in self._pending_probes:
            close_fds(fds)
            raise SessionFatalError(
                f"received control reply for unknown rpc_id {rpc_id}"
            )
        try:
            parsed = json.loads(body.decode("utf-8"))
        except Exception as exc:
            close_fds(fds)
            raise SessionFatalError(f"invalid control reply JSON: {exc}") from exc
        self._ready[rpc_id] = (parsed, fds)
        return True

    def wait_reply(
        self,
        sock: socket.socket,
        rpc_id: int,
        *,
        read_only: bool = False,
        timeout: float = 60.0,
    ) -> tuple[dict[str, Any], list[int]]:
        if self._closed:
            raise SessionFatalError("control mux closed")
        if (rpc_id in self._pending_probes) != read_only or (
            not read_only and rpc_id != self._active_mutation
        ):
            self.close()
            raise SessionFatalError("RPC is not pending in the requested mode")
        deadline = time.monotonic() + timeout
        while True:
            if rpc_id in self._ready:
                pair = self._ready.pop(rpc_id)
                if read_only:
                    self._pending_probes.discard(rpc_id)
                elif self._active_mutation == rpc_id:
                    self._active_mutation = None
                return pair
            try:
                if self._read_one(sock):
                    continue
            except SessionFatalError:
                self.close()
                raise
            try:
                _wait_poll(sock, select.POLLIN, deadline)
            except TimeoutError as exc:
                if self._reader.is_mid_frame:
                    self.close()
                    raise SessionFatalError("partial control frame timed out") from exc
                if not read_only:
                    self.close()
                    raise SessionFatalError(
                        f"mutating control RPC (rpc_id={rpc_id}) timed out"
                    ) from exc
                self._pending_probes.discard(rpc_id)
                if len(self._tombstones) >= CTRL_MAX_TOMBSTONES:
                    self.close()
                    raise SessionFatalError(
                        "control probe tombstone capacity exhausted"
                    ) from exc
                self._tombstones.append(rpc_id)
                raise ProbeTimedOutError(rpc_id) from exc
            except OSError as exc:
                self.close()
                raise SessionFatalError(str(exc)) from exc


def peer_closed(sock: socket.socket) -> bool:
    """Non-blocking check whether the remote peer closed the control Unix socket."""
    while True:
        try:
            data = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            return len(data) == 0
        except BlockingIOError:
            return False
        except InterruptedError:
            continue
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return False
            raise


__all__ = [
    "AccessRights",
    "AuxBufferAttach",
    "AuxItemStatus",
    "BackingOwnership",
    "CORE_SCHEMA_DIGEST",
    "CORE_SCHEMA_NAME",
    "CTRL_FD_MARKER",
    "CTRL_HDR_BYTES",
    "CTRL_KIND_REPLY",
    "CTRL_KIND_REQUEST",
    "CTRL_MAX_BODY_BYTES",
    "CTRL_MAX_FDS",
    "CTRL_MAX_TOMBSTONES",
    "CacheAuthority",
    "CacheEventKind",
    "CacheMedium",
    "CacheStorage",
    "CacheSyncOp",
    "CancelReason",
    "ChainResultKind",
    "ControlFrameReader",
    "ControlHeader",
    "ControlMux",
    "Coverage",
    "ENGINE_FD_ENV",
    "ExecMode",
    "ExecutionRole",
    "FAULT_CODE_SCHEMA_MISMATCH",
    "FAULT_EXT_MALFORMED",
    "FaultDomain",
    "FaultScope",
    "FinishReason",
    "InputSource",
    "KvLayout",
    "MEMBER_FLAG_DEPENDENT_POS",
    "MEMBER_FLAG_SAMPLE",
    "MEMBER_FLAG_SCORES",
    "MemberStatus",
    "MutationStatus",
    "OpStatusKind",
    "PROTOCOL_VERSION",
    "PartPlacement",
    "PartSpec",
    "PreparePurpose",
    "ProbeTimedOutError",
    "RegionBacking",
    "PlaneSpan",
    "SegmentedRegionSpec",
    "RegionBinding",
    "RegionHandleKind",
    "RequestOutcome",
    "SchedulerOwner",
    "SessionFatalError",
    "SessionState",
    "StepAction",
    "StepShape",
    "StorageMode",
    "StructuredFailure",
    "ThrottleState",
    "TransferOp",
    "TransferStatus",
    "close_fds",
    "compute_schema_digest",
    "validate_plan_id",
    "validate_selected",
    "wire_equal",
    "peer_closed",
    "send_frame",
    "validate_legal_combination",
    "validate_non_overlapping_views",
]
