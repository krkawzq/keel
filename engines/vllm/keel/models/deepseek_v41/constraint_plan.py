# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 byte vocabulary and control-token policy."""

from __future__ import annotations

import ctypes
import struct
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path

import numpy as np

from vllm.keel.runtime.constraint_plan import (
    BitmapPlanExt as BitmapPlanExt,
)
from vllm.keel.runtime.constraint_plan import (
    Plan as Plan,
)
from vllm.keel.runtime.constraint_plan import (
    Vocab as ByteVocab,
)
from vllm.keel.runtime.constraint_plan import (
    _LexicalExtension as _LexicalExtension,
)
from vllm.keel.runtime.constraint_plan import (
    encode_bitmap_effect as encode_bitmap_effect,
)
from vllm.keel.runtime.constraint_plan import (
    load_byte_level_vocab,
)

_GROUNDING_TOKENS = frozenset(
    {
        "<｜box｜>",
        "<｜/box｜>",
        "<｜point｜>",
        "<｜/point｜>",
        "<｜polygon｜>",
        "<｜/polygon｜>",
        "<｜ref｜>",
        "<｜/ref｜>",
    }
)
_UNBANNED_ADDED_TOKENS = (
    frozenset({"｜DSML｜", "<think>", "</think>", "<｜end▁of▁sentence｜>"})
    | _GROUNDING_TOKENS
)


class Vocab(ByteVocab):
    """Checkpoint token bytes, distinct native symbols and a byte-prefix index."""

    def __init__(
        self,
        decoded_tokens: Sequence[bytes],
        *,
        eos_id: int = 1,
        dsml_id: int = 128825,
        think_start_id: int = 128821,
        think_end_id: int = 128822,
        default_banned_ids: Sequence[int] = (),
        vocab_size: int | None = None,
    ) -> None:
        super().__init__(
            decoded_tokens,
            eos_id=eos_id,
            marker_id=dsml_id,
            reserved_ids=(dsml_id, think_start_id, think_end_id),
            default_banned_ids=default_banned_ids,
            vocab_size=vocab_size,
        )
        self.dsml_id = dsml_id
        self.think_start_id = think_start_id
        self.think_end_id = think_end_id

    @property
    def fingerprint_ids(self) -> tuple[int, ...]:
        return self.reserved_ids

    @cached_property
    def linker_pieces(self):
        pieces = [
            b"\xff" if t == self.dsml_id else p
            for t, p in enumerate(self.decoded_tokens)
        ]
        offsets = np.zeros(len(pieces) + 1, np.int32)
        np.cumsum(np.fromiter(map(len, pieces), np.int32), out=offsets[1:])
        data = np.frombuffer(b"".join(pieces), np.uint8)
        return offsets, data

    @classmethod
    def from_tokenizer_json(
        cls, tokenizer_json_path: str | Path, *, vocab_size: int | None = None
    ) -> Vocab:
        tokens, added = load_byte_level_vocab(tokenizer_json_path, vocab_size)
        return cls(
            tokens,
            eos_id=added["<｜end▁of▁sentence｜>"],
            dsml_id=added["｜DSML｜"],
            think_start_id=added["<think>"],
            think_end_id=added["</think>"],
            default_banned_ids=[
                t for text, t in added.items() if text not in _UNBANNED_ADDED_TOKENS
            ],
        )


def linker_library(vocab):
    """The isolated compiler receives the parent's extension without importing torch."""
    import sys

    grammar = sys.modules.get("vllm.keel.runtime.grammar")
    lib = getattr(vocab, "_linker", None) or getattr(grammar, "_native", None)
    return lib if hasattr(lib, "keel_link_plan") else None


def _make_plan(columns, vocab, base, initial):
    # Native vectors are borrowed only until keel_link_free. Concatenation
    # places suffix columns directly at their final offsets in the plan.
    def column(i, dtype=np.int32, prefix=None, bias=0):
        ptr, count = map(int, columns[i])
        a = np.frombuffer(
            (ctypes.c_byte * (count * np.dtype(dtype).itemsize)).from_address(ptr),
            dtype,
        )
        if bias:
            a += bias
        if prefix is None:
            return a.copy()
        return np.concatenate((prefix, a))

    n = len(base.mask_ids) if base else 0
    e = len(base.tokens) if base else 0
    words = (vocab.vocab_size + 31) // 32
    masks = column(0, prefix=base.masks.ravel() if base else None).reshape(-1, words)
    ids = column(
        1, prefix=base.mask_ids if base else None, bias=len(base.masks) if base else 0
    )
    offsets = column(2, prefix=base.offsets if base else np.zeros(1, np.int32), bias=e)
    defaults = column(5, prefix=base.defaults if base else None)
    if np.count_nonzero(defaults >= 0) * words * 4 > 80 << 20:
        return None
    bm = None
    if columns[7, 1] or columns[10, 1]:
        bm = BitmapPlanExt(
            *(column(i, np.uint64) for i in range(7, 12)),
            column(12, prefix=np.full(e, -1, np.int32)),
            column(13, prefix=np.zeros(n + 1, np.int32)),
            column(14),
            column(15, np.uint32),
            column(16),
        )
    plan = Plan(
        masks,
        ids,
        offsets,
        column(3, prefix=base.tokens if base else None),
        column(4, prefix=base.targets if base else None),
        defaults,
        column(6, prefix=base.effects if base else None) if base or bm else None,
        np.concatenate((base.contexts, np.zeros(len(ids) - n, np.int32)))
        if base
        else None,
        initial=initial,
        bitmap=bm,
    )
    return plan if plan.memory_size_bytes() <= 80 << 20 else None


def link_native(
    vocab, entry, builder, *, base=None, fixed=None, clones=None, initial=0, end=None
):
    """Link a bounded byte graph to an optional DSML prefix."""
    from vllm.keel.runtime.compile_budget import CompileLimit, check_budget

    from .schema_response import _lexical_rows

    lib = linker_library(vocab)
    fixed = fixed or {}
    clones = clones or {}
    text = builder.text_nodes if builder else {}
    overlays = builder.overlay_nodes if builder else {}
    response = base is None
    lexical = _lexical_rows(vocab, response)[0] if text or overlays else {}
    excluded = np.zeros(vocab.vocab_size, np.uint8)
    excluded[vocab.invalid_marker_pieces] = 1
    if not response:
        excluded[vocab.eos_id] = 1
    for t in vocab.default_banned_ids.union(vocab.reserved_ids if response else ()):
        if 0 <= t < len(excluded):
            excluded[t] = 1
    arrays = (*vocab.packed_trie, *vocab.linker_pieces, excluded)
    trie = struct.pack(
        "=7Qiii4x",
        *(a.ctypes.data for a in arrays),
        vocab.vocab_size,
        vocab.eos_id,
        vocab.dsml_id,
    )
    queue = [entry]
    ids = {entry: 0}
    nodes, edges = bytearray(), bytearray()
    candidates = []
    node_record = struct.Struct("=iiiiQQQQii")
    edge_record = struct.Struct("=iiQQQ")

    def intern(node):
        if node not in ids:
            ids[node] = len(queue)
            queue.append(node)
        return ids[node]

    for i, node in enumerate(queue):
        if i % 256 == 0:
            check_budget(0)
        if len(queue) > 65536 or len(edges) > 32 << 20:
            return None
        default = -1
        exceptions = None
        arcs = node.edges
        if node.fallback:
            arcs = node.fallback.edges | arcs
        if node in clones:
            src, _, _ = clones[node]
            row = fixed[src]
            if base.defaults[row] >= 0:
                default = intern(node.fallback or node)
                lo, hi = base.offsets[row : row + 2]
                exceptions = base.tokens[lo:hi]
        if node in text or node in overlays:
            if node in overlays:
                source, group, overrides = overlays[node]
                # Unknown key prefixes continue in the corresponding lexical
                # state. Prohibited exact names cannot take its closing quote.
                arcs = group[source].edges | arcs
                if node in builder.dead_leaves:
                    arcs.pop(34, None)
            else:
                source, group = text[node]
                overrides = ()
            _, indices, _, fallback, _ = lexical[source]
            if overrides:
                from .schema_tools import _pieces

                groups = _pieces(vocab)[0]
                visits = sum(len(groups.get(b, ())) for b in overrides)
                check_budget(1 + visits // 2 + len(indices) // 64)
            if fallback >= 0:
                default = intern(group[fallback])
                exceptions = indices
                if overrides:
                    extra = np.fromiter(
                        (t for b in overrides for t, _ in groups.get(b, ())), np.int32
                    )
                    exceptions = np.union1d(indices, extra)
                if not response:
                    arcs = arcs | {255: group[fallback]}
        begin = len(edges) // edge_record.size
        for b, target in sorted(arcs.items()):
            clear = require = bit = 0
            if node.actions and b in node.actions:
                action = node.actions[b]
                kind, spec = action[:2]
                if kind == "key_end":
                    bit = action[2]
                elif kind in ("enter", "close"):
                    clear = spec.slice_mask
                    if kind == "close":
                        require = spec.required
                else:
                    raise ValueError("unknown schema action")
            edges.extend(edge_record.pack(b, intern(target), clear, require, bit))
        ptr = count = 0
        if exceptions is not None:
            candidates.append(exceptions)
            ptr, count = exceptions.ctypes.data, len(exceptions)
        eos = 2 if node is end else int(response and node in builder.eos_nodes)
        nodes.extend(
            node_record.pack(
                begin,
                len(edges) // edge_record.size,
                fixed.get(node, -1),
                default,
                node.known_zero,
                node.key_wait[1] if node.key_wait else 0,
                node.close_req.required if node.close_req else 0,
                ptr,
                count,
                eos,
            )
        )

    columns = np.empty((17, 2), np.uint64)
    work = ctypes.c_int()
    ptr = ctypes.c_void_p
    link = lib.keel_link_plan
    link.restype = ptr
    link.argtypes = (ptr, ptr, ptr, ctypes.c_int, ctypes.c_int, ptr, ptr)
    lib.keel_link_free.argtypes = (ptr,)
    lib.keel_link_free.restype = None
    result = link(
        trie,
        np.frombuffer(nodes, np.uint8).ctypes.data,
        np.frombuffer(edges, np.uint8).ctypes.data,
        len(queue),
        len(base.mask_ids) if base else 0,
        columns.ctypes.data,
        ctypes.byref(work),
    )
    if not result:
        if work.value < 0:
            raise CompileLimit("native plan allocation failed")
        if work.value > 65536:
            raise CompileLimit("native plan expansion exceeds budget")
        check_budget(work.value)
        return None
    try:
        check_budget(work.value)
        return _make_plan(columns, vocab, base, initial)
    finally:
        lib.keel_link_free(result)
