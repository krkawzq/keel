# SPDX-License-Identifier: Apache-2.0
"""Private packed inputs and graph configuration for the numerical kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

from vllm.keel.ipc.protocol import ExecMode, FinishReason, PreparePurpose


class InputSource(IntEnum):
    TOKENS = 0
    USE_LAST_SAMPLED = 1
    USE_DRAFT_BUFFER = 2


@dataclass(frozen=True)
class StepBucket:
    mode: ExecMode | int
    rows: list[int]
    contexts: list[int]


@dataclass(frozen=True)
class ModeWorkspace:
    mode: ExecMode
    bytes: int


@dataclass(frozen=True)
class PrepareReport:
    purpose: PreparePurpose
    preserved_kv: bool
    captured_buckets: list[StepBucket] | None = None
    mode_workspaces: list[ModeWorkspace] | None = None


@dataclass(frozen=True)
class PrepareResult:
    buckets: list[StepBucket] = field(default_factory=list)
    report: PrepareReport | None = None


@dataclass(frozen=True, slots=True)
class PrefetchMediaOp:
    media_id: bytes  # 16 bytes
    buf_id: int
    offset: int
    byte_len: int
    width: int
    height: int
    grid_h: int
    grid_w: int
    flags: int = 0
    meta: bytes = b""


@dataclass(frozen=True, slots=True)
class EvictMediaOp:
    media_id: bytes  # 16 bytes


@dataclass(frozen=True, slots=True)
class StepEngramRef:
    format: int  # 0 = PackedFp8E8m0, 1 = Bf16
    buf_id: int
    num_layers: int
    n_hash_cols: int
    head_dim: int
    num_tokens: int
    rows_offset: int
    rows_byte_len: int
    mask_offset: int
    mask_byte_len: int

    def bytes_per_head(self) -> int:
        if self.format == 0:
            return self.head_dim + self.head_dim // 32
        if self.format == 1:
            return self.head_dim * 2
        raise ValueError(f"unknown EngramRowFormat {self.format}")


@dataclass(frozen=True, slots=True)
class MediaSpanRef:
    media_id: bytes  # 16 bytes
    token_offset: int
    token_len: int
    embed_offset: int


@dataclass(frozen=True, slots=True)
class StepMemberPrefillExt:
    late_from: int | None = None
    seed_from: int | None = None
    cached_tokens: int = 0


@dataclass(frozen=True, slots=True)
class TokenLogprob:
    logprob: float
    top_logprobs: list[tuple[int, float]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class StepMember:
    slot: int
    input_source: InputSource
    spec_width: int
    position: int
    flags: int
    tokens_offset: int
    tokens_len: int
    prefill: StepMemberPrefillExt | None = None
    spans: tuple[MediaSpanRef, ...] = ()


@dataclass(slots=True)
class StepBatch:
    mode: ExecMode | int
    flags: int = 0
    members: list[StepMember] = field(default_factory=list)
    tokens: list[int] = field(default_factory=list)
    engram: StepEngramRef | None = None
    lookup: tuple | None = None


@dataclass(frozen=True, slots=True)
class OpFault:
    op_index: int
    slot: int
    code: int


@dataclass(slots=True)
class MemberResult:
    slot: int
    committed_pos: int
    accepted_drafts: int = 0
    finish: FinishReason | None = None
    fault: int | None = None
    tokens: list[int] = field(default_factory=list)
    scores: list[TokenLogprob] = field(default_factory=list)
