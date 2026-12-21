# SPDX-License-Identifier: Apache-2.0
"""Byte graph nodes, scalar layouts and bitmap guards for bounded schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .constraint_plan import BitmapPlanExt


@dataclass(frozen=True)
class _ObjSpec:
    """Bit-slice descriptor for one closed object."""

    obj_id: int
    offset: int
    width: int
    slice_mask: int
    required: int


class _Node:
    __slots__ = (
        "edges",
        "fallback",
        "actions",
        "key_wait",
        "known_zero",
        "close_req",
    )

    def __init__(
        self,
        fallback=None,
        *,
        key_wait: tuple[_ObjSpec, int] | None = None,
        known_zero: int = 0,
        close_req: _ObjSpec | None = None,
    ):
        self.edges = {}
        self.fallback = fallback
        self.actions: dict[int, tuple] | None = None
        self.key_wait = key_wait
        self.known_zero = known_zero
        self.close_req = close_req

    def set_action(self, byte: int, action: tuple) -> None:
        if self.actions is None:
            self.actions = {byte: action}
        else:
            self.actions[byte] = action

    def copy_edges_from(self, other: _Node, *, skip: bytes = b"") -> None:
        for byte, target in other.edges.items():
            if byte in skip:
                continue
            self.edges[byte] = target
            if other.actions and byte in other.actions:
                self.set_action(byte, other.actions[byte])

    def add(self, literal: bytes, target=None):
        node = self
        for i, byte in enumerate(literal):
            last = i + 1 == len(literal)
            if byte not in node.edges:
                node.edges[byte] = target if last and target else _Node()
            elif last and target and node.edges[byte] is not target:
                raise ValueError("duplicate or ambiguous literal")
            node = node.edges[byte]
        return node


def _step_bitmap_action(
    action: tuple | None,
    m0: int,
    m1: int,
    newly_open: frozenset[int],
    set_bits: int,
    cleared: int,
    start_kz: int,
):
    """Apply one byte-edge bitmap action; return None if unsatisfiable."""
    if action is None:
        return m0, m1, newly_open, set_bits, cleared
    kind = action[0]
    if kind == "enter":
        spec = action[1]
        return (
            m0,
            m1,
            newly_open | {spec.obj_id},
            set_bits & ~spec.slice_mask,
            cleared | spec.slice_mask,
        )
    if kind == "key_end":
        spec, bit = action[1], action[2]
        if set_bits & bit:
            return None
        if spec.obj_id not in newly_open:
            if m1 & bit:
                return None
            if not (start_kz & bit):
                m0 |= bit
        return m0, m1, newly_open, set_bits | bit, cleared
    if kind == "close":
        spec = action[1]
        rem_req = spec.required & ~set_bits
        if spec.obj_id in newly_open:
            if rem_req:
                return None
            return (
                m0,
                m1,
                newly_open - {spec.obj_id},
                set_bits & ~spec.slice_mask,
                cleared,
            )
        if (m0 | start_kz) & rem_req:
            return None
        return (
            m0,
            m1 | rem_req,
            newly_open,
            set_bits & ~spec.slice_mask,
            cleared | spec.slice_mask,
        )
    raise ValueError(f"unknown bitmap action {kind}")


def _finalize_bitmap_guard(
    target: _Node,
    m0: int,
    m1: int,
    newly_open: frozenset[int],
    set_bits: int,
    start_kz: int,
) -> tuple[int, int, int] | None:
    """Finalize (must_be_0, must_be_1, any_of_0) at a token's ending node."""
    if target.close_req is not None:
        spec = target.close_req
        rem_req = spec.required & ~set_bits
        if spec.obj_id in newly_open:
            if rem_req:
                return None
        else:
            if (m0 | start_kz) & rem_req:
                return None
            m1 |= rem_req
    a0 = 0
    if target.key_wait is not None:
        spec, reach = target.key_wait
        avail = reach & ~set_bits
        if not avail:
            return None
        if spec.obj_id not in newly_open:
            if not (avail & (m0 | start_kz)):
                avail &= ~m1
                if not avail:
                    return None
                a0 = avail
    return m0, m1, a0


def _pack_guarded_words(
    guarded_tokens: list[tuple[int, int]],
) -> tuple[list[int], list[int], list[int]]:
    """Collapse (token, guard_id) pairs into sorted (word_idx, bitmask, guard_id) entries."""
    if not guarded_tokens:
        return [], [], []
    by_wg: dict[tuple[int, int], int] = {}
    for tok, gid in guarded_tokens:
        key = (tok >> 5, gid)
        by_wg[key] = by_wg.get(key, 0) | (1 << (tok & 31))
    words: list[int] = []
    bits: list[int] = []
    guards: list[int] = []
    for (w, gid), bmask in sorted(by_wg.items()):
        words.append(w)
        bits.append(bmask)
        guards.append(gid)
    return words, bits, guards


def _build_bitmap_ext(
    guard_map: dict[tuple[int, int, int], int],
    effect_map: dict[tuple[int, int], int],
    edge_guards: np.ndarray,
    g_offsets: list[int],
    g_words: list[int],
    g_bits: list[int],
    g_guards: list[int],
) -> BitmapPlanExt:
    ng = len(guard_map)
    nf = len(effect_map)
    m0 = np.empty(ng, dtype=np.uint64)
    m1 = np.empty(ng, dtype=np.uint64)
    a0 = np.empty(ng, dtype=np.uint64)
    for (gm0, gm1, ga0), idx in guard_map.items():
        m0[idx] = gm0
        m1[idx] = gm1
        a0[idx] = ga0
    clr = np.empty(nf, dtype=np.uint64)
    stb = np.empty(nf, dtype=np.uint64)
    for (c, s), idx in effect_map.items():
        clr[idx] = c
        stb[idx] = s
    return BitmapPlanExt(
        guards_m0=m0,
        guards_m1=m1,
        guards_a0=a0,
        effects_clr=clr,
        effects_set=stb,
        edge_guards=np.ascontiguousarray(edge_guards, dtype=np.int32),
        g_offsets=np.asarray(g_offsets, dtype=np.int32),
        g_words=np.asarray(g_words, dtype=np.int32),
        g_bits=np.asarray(g_bits, dtype=np.uint32),
        g_guards=np.asarray(g_guards, dtype=np.int32),
    )


@dataclass(frozen=True)
class SingleParameter:
    """One closed field, or an empty object when name is absent."""

    name: bytes | None = None
    required: bool = False
    raw: bool = False
    strings: tuple[bytes, ...] = ()
    constants: tuple[bytes, ...] = ()
    numeric: tuple[tuple[bool, tuple[tuple[int, int], ...]], ...] = ()
    json_rule: Any = field(default=None, compare=False, hash=False)
    json_key: Any = None

    def bind_scalars(self, root, trailing):
        for value in self.constants:
            close = root.add(value)
            close.copy_edges_from(trailing)
        rows = [root] + [_Node() for _ in self.numeric[1:]]
        for row, (complete, transitions) in zip(rows, self.numeric):
            if complete:
                row.copy_edges_from(trailing)
            for byte, nxt in transitions:
                row.edges[byte] = rows[nxt]
