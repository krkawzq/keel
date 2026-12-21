# SPDX-License-Identifier: Apache-2.0
"""Immutable token transducers shared by constrained decoding and speculative preview."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import InitVar, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np

if TYPE_CHECKING:
    from .grammar import GrammarBackend

__all__ = ["Vocab", "Plan", "BitmapPlanExt", "BITMAP_EFFECT_FLAG", "encode_bitmap_effect"]

BITMAP_EFFECT_FLAG = 0x8000


def encode_bitmap_effect(index: int) -> int:
    """Pack a bitmap effect table index into an int32 transition effect word.

    Bit 15 (0x8000) is always zero for 2-bit JSON depth-stack effects (max_push <= 8),
    so both effect kinds can coexist inside a single Plan.
    """
    if not 0 <= index < (1 << 31):
        raise ValueError("bitmap effect index out of range")
    raw = ((index >> 15) << 16) | BITMAP_EFFECT_FLAG | (index & 0x7FFF)
    return raw - (1 << 32) if (raw & 0x80000000) else raw


@dataclass(frozen=True, eq=False)
class BitmapPlanExt:
    """Optional seen-field bitmap guards and effects for bounded closed schemas.

    Each guard predicate evaluates against the 64-bit per-request ``stack`` word:
      ``(seen & m0) == 0 and (seen & m1) == m1 and (a0 == 0 or (seen & a0) != a0)``
    Each bitmap effect updates ``seen = (seen & ~clr) | set_bits``.
    """

    guards_m0: np.ndarray    # uint64 [G]
    guards_m1: np.ndarray    # uint64 [G]
    guards_a0: np.ndarray    # uint64 [G]
    effects_clr: np.ndarray  # uint64 [F]
    effects_set: np.ndarray  # uint64 [F]
    edge_guards: np.ndarray  # int32 [E], -1 = unconditional
    g_offsets: np.ndarray    # int32 [S + 1]
    g_words: np.ndarray      # int32 [GW], sorted ascending per state
    g_bits: np.ndarray       # uint32 [GW], mask bits OR'd into word
    g_guards: np.ndarray     # int32 [GW], guard index per word entry

    def memory_size_bytes(self) -> int:
        return sum(
            t.nbytes for t in vars(self).values() if isinstance(t, np.ndarray)
        )


def _build_gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B: dict[str, int] = _build_gpt2_unicode_to_byte()


def decode_byte_level_piece(piece: str) -> bytes:
    """Decode a ByteLevel BPE / added token string to exact UTF-8 bytes."""
    out = bytearray()
    u2b = _GPT2_U2B
    for ch in piece:
        b = u2b.get(ch)
        if b is not None:
            out.append(b)
        else:
            out.extend(ch.encode("utf-8"))
    return bytes(out)


# ---------------------------------------------------------------------------
# Static Model-Level Vocabulary Byte Trie (built once & cached per tokenizer)
# ---------------------------------------------------------------------------


class _ByteTrieNode:
    __slots__ = ("children", "token_ids")

    def __init__(self) -> None:
        self.children: dict[int, _ByteTrieNode] = {}
        self.token_ids: list[int] = []


class Vocab:
    """Checkpoint token bytes, distinct native symbols and a byte-prefix index."""

    grammar_backend: ClassVar[GrammarBackend | None] = None

    def __init__(
        self,
        decoded_tokens: Sequence[bytes],
        *,
        eos_id: int,
        reserved_ids: Sequence[int] = (),
        marker_id: int | None = None,
        default_banned_ids: Sequence[int] = (),
        vocab_size: int | None = None,
    ) -> None:
        self.decoded_tokens = tuple(decoded_tokens)
        self.vocab_size = len(decoded_tokens)
        if vocab_size is not None and vocab_size != self.vocab_size:
            raise ValueError("unexpected checkpoint vocabulary size")
        if not 0 <= eos_id < self.vocab_size:
            raise ValueError("EOS outside vocabulary")
        self.eos_id = eos_id
        self.reserved_ids = tuple(reserved_ids)
        self.marker_id = marker_id
        self.default_banned_ids = frozenset(default_banned_ids)
        # Near the parser's depth limit even a token that immediately
        # closes a container can overflow before its net stack edit.
        self.open_counts = np.fromiter(
            (p.count(b"[") + p.count(b"{") for p in decoded_tokens),
            dtype=np.int32, count=self.vocab_size,
        )
        self.max_opens = int(self.open_counts.max(initial=0))
        self.byte_trie_root = _ByteTrieNode()
        self.invalid_marker_pieces = []
        for tid, piece in enumerate(self.decoded_tokens):
            if (
                tid in (eos_id, marker_id)
                or tid in self.default_banned_ids
                or not piece
            ):
                continue
            if b"\xff" in piece:
                self.invalid_marker_pieces.append(tid)
                continue
            node = self.byte_trie_root
            for b in piece:
                child = node.children.get(b)
                if child is None:
                    child = node.children[b] = _ByteTrieNode()
                node = child
            node.token_ids.append(tid)

    @cached_property
    def packed_trie(self):
        """BFS numbering makes the child of edge i implicitly i + 1."""
        from .compile_budget import check_budget

        queue = [self.byte_trie_root]
        edges, offsets = [0], [0]
        labels, ids = [], []
        for i, node in enumerate(queue):
            if not i % 1024:
                check_budget()
            for byte, child in sorted(node.children.items()):
                labels.append(byte)
                queue.append(child)
            edges.append(len(labels))
            ids.extend(node.token_ids)
            offsets.append(len(ids))
        return tuple(np.asarray(a, np.int32) for a in (edges, labels, offsets, ids))

    @property
    def fingerprint_ids(self) -> tuple:
        return (self.marker_id, *self.reserved_ids)

    def json_exclusions(self, *, embedded: bool = False) -> frozenset[int]:
        excluded = self.default_banned_ids.union((self.eos_id,))
        return excluded if embedded else excluded.union(self.reserved_ids)

    @classmethod
    def from_tokenizer_json(
        cls, tokenizer_json_path: str | Path, *, eos_id: int, vocab_size=None
    ) -> Vocab:
        tokens, added = load_byte_level_vocab(tokenizer_json_path, vocab_size)
        return cls(tokens, eos_id=eos_id, default_banned_ids=tuple(added.values()))


def load_byte_level_vocab(path: str | Path, vocab_size: int | None):
    """Read byte-level BPE pieces and the literal UTF-8 added-token overlay."""
    raw = json.loads(Path(path).read_bytes())
    if raw["decoder"]["type"] != "ByteLevel":
        raise ValueError("Constraints require ByteLevel token bytes")
    base = raw["model"]["vocab"]
    added = {e["content"]: e["id"] for e in raw.get("added_tokens", ())}
    size = max(max(base.values()), max(added.values(), default=-1)) + 1
    if vocab_size is not None and size > vocab_size:
        raise ValueError("token IDs exceed model vocabulary")
    tokens = [b""] * (vocab_size or size)
    for piece, token in base.items():
        tokens[token] = decode_byte_level_piece(piece)
    for text, token in added.items():
        tokens[token] = text.encode("utf-8")
    return tokens, added


@dataclass(frozen=True)
class _LexicalExtension:
    """Construction evidence for appending literal transitions to a template.

    Literal edges have no stack effect. A cloned lexical row retains its
    explicit token set and only changes destinations. Removing an explicit
    token from its mask therefore cannot change its default-loop bitset.
    """

    prefix: Plan
    suffix_forced: np.ndarray
    cloned_defaults: dict[int, int]


@dataclass(frozen=True, eq=False)
class Plan:
    """CSR transitions indexed by the control state and a bounded stack suffix.

    Each transition can remove and push two-bit frames. The full committed
    stack is kept without truncation. A preview needs only the suffix reachable
    by the draft window. Mask identity is independent of transition identity.
    """

    masks: np.ndarray
    mask_ids: np.ndarray
    offsets: np.ndarray
    tokens: np.ndarray
    targets: np.ndarray
    defaults: np.ndarray
    effects: np.ndarray | None = None
    contexts: np.ndarray | None = None
    initial: int = 0
    bitmap: BitmapPlanExt | None = None
    bitmap_bits: int = field(init=False)
    max_pop: int = field(init=False)
    max_push: int = field(init=False)
    uses_depth_stack: bool = field(init=False)
    forced: np.ndarray = field(init=False, repr=False)
    loops: dict[int, bytes] = field(init=False, repr=False)

    _extension: InitVar[_LexicalExtension | None] = None

    def __post_init__(self, _extension: _LexicalExtension | None) -> None:
        states = len(self.mask_ids)
        edges = len(self.tokens)
        if not 0 <= self.initial < states or self.masks.ndim != 2:
            raise ValueError("invalid start state or masks")
        for data, shape in (
            (self.masks, self.masks.shape),
            (self.mask_ids, (states,)),
            (self.offsets, (states + 1,)),
            (self.tokens, (edges,)),
            (self.targets, (edges,)),
            (self.defaults, (states,)),
            (self.effects, (edges,)),
            (self.contexts, (states,)),
        ):
            if data is not None and (
                data.dtype != np.int32
                or data.shape != shape
                or not data.flags.c_contiguous
            ):
                raise ValueError(
                    "plan tables must be contiguous int32 arrays of matching dimensions"
                )
        if (
            self.offsets[0] != 0
            or self.offsets[-1] != edges
            or np.any(self.offsets[1:] < self.offsets[:-1])
            or self.mask_ids.min() < 0
            or self.mask_ids.max() >= len(self.masks)
        ):
            raise ValueError("invalid constraint table offsets")

        if self.bitmap is not None:
            bm = self.bitmap
            ng = len(bm.guards_m0)
            nf = len(bm.effects_clr)
            gw = len(bm.g_words)
            for data, dtype, shape in (
                (bm.guards_m0, np.uint64, (ng,)),
                (bm.guards_m1, np.uint64, (ng,)),
                (bm.guards_a0, np.uint64, (ng,)),
                (bm.effects_clr, np.uint64, (nf,)),
                (bm.effects_set, np.uint64, (nf,)),
                (bm.edge_guards, np.int32, (edges,)),
                (bm.g_offsets, np.int32, (states + 1,)),
                (bm.g_words, np.int32, (gw,)),
                (bm.g_bits, np.uint32, (gw,)),
                (bm.g_guards, np.int32, (gw,)),
            ):
                if (
                    data.dtype != dtype
                    or data.shape != shape
                    or not data.flags.c_contiguous
                ):
                    raise ValueError("invalid bitmap constraint extension layout")
            if (
                bm.g_offsets[0] != 0
                or bm.g_offsets[-1] != gw
                or np.any(bm.g_offsets[1:] < bm.g_offsets[:-1])
            ):
                raise ValueError("invalid bitmap guard offsets")

        bitmap_bits = 0
        if self.bitmap is not None:
            bitmap_bits = int(self.bitmap.effects_set.max(initial=0)).bit_length()
        object.__setattr__(self, "bitmap_bits", bitmap_bits)
        if _extension is not None:
            self._link_metadata(_extension)
            return

        max_pop = max_push = 0
        uses_depth_stack = False
        if self.effects is not None and self.effects.size:
            eff_u32 = self.effects.view(np.uint32)
            stack_mask = (eff_u32 != 0) & ((eff_u32 & BITMAP_EFFECT_FLAG) == 0)
            if np.any(stack_mask):
                uses_depth_stack = True
                stack_effs = eff_u32[stack_mask]
                max_pop = int((stack_effs & 255).max())
                max_push = int(((stack_effs >> 8) & 255).max())
                if max_push > 8:
                    raise ValueError("constraint effect exceeds packed frame capacity")
        object.__setattr__(self, "max_pop", max_pop)
        object.__setattr__(self, "max_push", max_push)
        object.__setattr__(self, "uses_depth_stack", uses_depth_stack)

        # A structural literal can have many tokenizations. Only a single
        # set bit in the entire vocabulary can prove a forced proposal.
        forced = np.full(len(self.masks), -1, np.int32)
        for i in np.flatnonzero(np.count_nonzero(self.masks, axis=1) == 1):
            word = int(np.flatnonzero(self.masks[i])[0])
            bits = int(self.masks[i, word]) & 0xFFFFFFFF
            if not bits & (bits - 1):
                forced[i] = word * 32 + bits.bit_length() - 1
        object.__setattr__(self, "forced", forced)
        # Commit common text pieces with one membership test. Explicit
        # edges can edit the stack even if their destination is unchanged.
        loops = {}
        packed_masks = {}
        for row in np.flatnonzero(self.defaults >= 0):
            bits = np.unpackbits(
                self.masks[self.mask_ids[row]].view(np.uint8), bitorder="little"
            )
            bits[self.tokens[self.offsets[row] : self.offsets[row + 1]]] = 0
            packed = np.packbits(bits, bitorder="little").tobytes()
            loops[int(row)] = packed_masks.setdefault(packed, packed)
        object.__setattr__(self, "loops", loops)

    def _link_metadata(self, extension: _LexicalExtension) -> None:
        prefix = extension.prefix
        first_state, first_edge = len(prefix.mask_ids), len(prefix.tokens)
        suffix_eff = (
            self.effects[first_edge:].view(np.uint32)
            if self.effects is not None
            else None
        )
        has_stack_suffix = bool(
            suffix_eff is not None
            and np.any((suffix_eff != 0) & ((suffix_eff & BITMAP_EFFECT_FLAG) == 0))
        )
        if (
            first_state >= len(self.mask_ids)
            or self.offsets[first_state] != first_edge
            or self.masks.shape[1] != prefix.masks.shape[1]
            or len(prefix.masks) + len(extension.suffix_forced) != len(self.masks)
            or self.effects is None
            or has_stack_suffix
        ):
            raise ValueError("invalid lexical extension")
        object.__setattr__(self, "max_pop", prefix.max_pop)
        object.__setattr__(self, "max_push", prefix.max_push)
        object.__setattr__(self, "uses_depth_stack", prefix.uses_depth_stack)
        object.__setattr__(
            self, "forced", np.concatenate((prefix.forced, extension.suffix_forced))
        )
        loops = prefix.loops.copy()
        for i in np.flatnonzero(self.defaults[first_state:] >= 0):
            row = first_state + int(i)
            loops[row] = prefix.loops[extension.cloned_defaults[row]]
        object.__setattr__(self, "loops", loops)

    def memory_size_bytes(self) -> int:
        total = sum(
            t.nbytes for t in vars(self).values() if isinstance(t, np.ndarray)
        ) + sum(map(len, set(self.loops.values())))
        if self.bitmap is not None:
            total += self.bitmap.memory_size_bytes()
        return total

    def row(self, state: int, stack: int) -> int:
        return (
            state
            if self.contexts is None
            else state + (stack & int(self.contexts[state]))
        )

    def row_has_guards(self, row: int) -> bool:
        if self.bitmap is None:
            return False
        return bool(self.bitmap.g_offsets[row] < self.bitmap.g_offsets[row + 1])

    def eval_guard(self, gid: int, stack: int) -> bool:
        bm = self.bitmap
        assert bm is not None
        s = stack & 0xFFFFFFFFFFFFFFFF
        if s & int(bm.guards_m0[gid]):
            return False
        m1 = int(bm.guards_m1[gid])
        if (s & m1) != m1:
            return False
        a0 = int(bm.guards_a0[gid])
        return a0 == 0 or (s & a0) != a0

    def mask(self, state: int, stack: int = 0) -> np.ndarray:
        """Return the full-vocabulary allow bitmask for ``(state, stack)``."""
        row = self.row(state, stack)
        base = self.masks[self.mask_ids[row]]
        bm = self.bitmap
        if bm is None:
            return base
        lo = int(bm.g_offsets[row])
        hi = int(bm.g_offsets[row + 1])
        if lo == hi:
            return base
        out = base.copy()
        out_u32 = out.view(np.uint32)
        s = np.uint64(stack & 0xFFFFFFFFFFFFFFFF)
        gids = bm.g_guards[lo:hi]
        m0 = bm.guards_m0[gids]
        m1 = bm.guards_m1[gids]
        a0 = bm.guards_a0[gids]
        ok = ((s & m0) == 0) & ((s & m1) == m1) & ((a0 == 0) | ((s & a0) != a0))
        if np.any(ok):
            np.bitwise_or.at(out_u32, bm.g_words[lo:hi][ok], bm.g_bits[lo:hi][ok])
        return out

    def step(self, state: int, stack: int, token: int) -> tuple[int, int]:
        if state < 0:
            return -1, stack
        row = self.row(state, stack)
        lo = int(self.offsets[row])
        hi = int(self.offsets[row + 1])
        if lo != hi:
            index = lo + int(self.tokens[lo:hi].searchsorted(token))
            if index < hi and int(self.tokens[index]) == token:
                if self.bitmap is not None:
                    gid = int(self.bitmap.edge_guards[index])
                    if gid >= 0 and not self.eval_guard(gid, stack):
                        return -1, stack
                if self.effects is not None:
                    effect = int(self.effects[index]) & 0xFFFFFFFF
                    if effect:
                        if (effect & BITMAP_EFFECT_FLAG) and self.bitmap is not None:
                            eidx = ((effect >> 16) << 15) | (effect & 0x7FFF)
                            clr = int(self.bitmap.effects_clr[eidx])
                            st_b = int(self.bitmap.effects_set[eidx])
                            stack = ((stack & 0xFFFFFFFFFFFFFFFF) & ~clr) | st_b
                        else:
                            stack >>= 2 * (effect & 255)
                            stack = (stack << (2 * ((effect >> 8) & 255))) | (
                                effect >> 16
                            )
                return int(self.targets[index]), stack
        return int(self.defaults[row]), stack
