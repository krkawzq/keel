# SPDX-License-Identifier: Apache-2.0
"""Compile JSON pieces into lexical states and two-bit stack operations.

Only token-local context varies by stack suffix. A token that neither inspects
nor closes a parent container needs one row regardless of nesting depth.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .compile_budget import check_budget
from .constraint_plan import Plan, Vocab

_ROOT, _FINISHED, _OBJECT, _ARRAY, _KEY, _COLON, _VALUE, _AFTER, _DELIMITER = range(9)
_INVALID, _PUSH_ARRAY, _PUSH_OBJECT, _END_ARRAY, _END_OBJECT, _COMMA, _END_VALUE = range(
    -1, -8, -1
)
_WS = b" \t\n\r"
_DIGIT = b"0123456789"
_HEX = _DIGIT + b"ABCDEFabcdef"
_UNKNOWN = 3  # next frame below the visible suffix


def _lexicon(terminator: bytes = b"") -> list[list[int]]:
    """Build a byte lexer. Negative destinations require the container stack."""
    rows: list[list[int]] = []

    def new() -> int:
        rows.append([_INVALID] * 256)
        return len(rows) - 1

    def edge(source: int, chars: bytes | range, target: int) -> None:
        for c in chars:
            rows[source][c] = target

    for _ in range(_DELIMITER + 1):
        new()
    for state in (_ROOT, _KEY, _VALUE, _AFTER, _COLON):
        edge(state, _WS, state)
    edge(_ROOT, b"{", _PUSH_OBJECT)
    edge(_VALUE, b"{", _PUSH_OBJECT)
    edge(_VALUE, b"[", _PUSH_ARRAY)
    edge(_COLON, b":", _VALUE)
    edge(_AFTER, b",", _COMMA)
    edge(_AFTER, b"]", _END_ARRAY)
    edge(_AFTER, b"}", _END_OBJECT)
    if terminator:
        edge(_AFTER, terminator[:1], _END_VALUE)
        edge(_DELIMITER, terminator[1:], _FINISHED)

    for literal in (b"true", b"false", b"null"):
        state = _VALUE
        for i, c in enumerate(literal):
            target = _AFTER if i == len(literal) - 1 else new()
            rows[state][c] = target
            state = target

    minus, zero, integer, dot, frac, exp, sign, power = (new() for _ in range(8))
    for state in (zero, integer, frac, power):
        rows[state][:] = rows[_AFTER]
    edge(_VALUE, b"-", minus)
    for state in (_VALUE, minus):
        edge(state, b"0", zero)
        edge(state, _DIGIT[1:], integer)
    edge(integer, _DIGIT, integer)
    for state in (zero, integer):
        edge(state, b".", dot)
    for state in (dot, frac):
        edge(state, _DIGIT, frac)
    for state in (zero, integer, frac):
        edge(state, b"eE", exp)
    edge(exp, b"+-", sign)
    for state in (exp, sign, power):
        edge(state, _DIGIT, power)

    for start, finish in ((_KEY, _COLON), (_VALUE, _AFTER)):
        text, escape = new(), new()
        edge(start, b'"', text)
        edge(text, range(32, 128), text)
        edge(text, b'"', finish)
        edge(text, b"\\", escape)
        edge(escape, b'"\\/bfnrt', text)

        # A leading high surrogate obliges a low surrogate escape. Keep the
        # two paths distinct even when a BPE piece ends halfway through either.
        u, second, third, fourth, d = (new() for _ in range(5))
        edge(escape, b"u", u)
        edge(u, _HEX, second)
        edge(u, b"dD", d)
        edge(second, _HEX, third)
        edge(d, b"01234567", third)
        edge(third, _HEX, fourth)
        edge(fourth, _HEX, text)
        state = d
        for chars in (b"89abAB", _HEX, _HEX, b"\\", b"u", b"dD"):
            target = new()
            edge(state, chars, target)
            state = target
        edge(state, b"cdefCDEF", third)

        # UTF-8 scalar values, excluding overlong encodings and surrogate codepoints.
        tail1, tail2, tail3 = new(), new(), new()
        for source, target in ((tail1, text), (tail2, tail1), (tail3, tail2)):
            edge(source, range(0x80, 0xC0), target)
        edge(text, range(0xC2, 0xE0), tail1)
        edge(text, range(0xE1, 0xF0), tail2)
        edge(text, range(0xF1, 0xF4), tail3)
        for lead, lo, hi, rest in (
            (0xE0, 0xA0, 0xC0, tail1),
            (0xED, 0x80, 0xA0, tail1),
            (0xF0, 0x90, 0xC0, tail2),
            (0xF4, 0x80, 0x90, tail2),
        ):
            first = new()
            rows[text][lead] = first
            edge(first, range(lo, hi), rest)

    # An empty container can close here. After a comma a member is mandatory.
    for initial, required, char, action in (
        (_OBJECT, _KEY, b"}", _END_OBJECT),
        (_ARRAY, _VALUE, b"]", _END_ARRAY),
    ):
        rows[initial][:] = rows[required]
        edge(initial, _WS, initial)
        edge(initial, char, action)
    if terminator:
        rows[_ROOT][:] = rows[_VALUE]
    return rows


def _walk(
    lexer: list[list[int]], state: int, stack: int, piece: bytes
) -> tuple[int, int] | None:
    """Return the destination and net stack edit, or request a deeper suffix."""
    pop = push = 0
    for c in piece:
        state = lexer[state][c]
        if state >= 0:
            continue
        if state == _INVALID:
            return _INVALID, 0
        if state in (_PUSH_ARRAY, _PUSH_OBJECT):
            array = state == _PUSH_ARRAY
            stack = (stack << 2) | (1 if array else 2)
            push += 1
            state = _ARRAY if array else _OBJECT
            continue

        frame = stack & 3
        if frame == _UNKNOWN:
            return None
        if state == _END_VALUE:
            if frame:
                return _INVALID, 0
            state = _DELIMITER
        elif state == _COMMA:
            if not frame:
                return _INVALID, 0
            state = _VALUE if frame == 1 else _KEY
        else:
            if frame != (1 if state == _END_ARRAY else 2):
                return _INVALID, 0
            stack >>= 2
            if push:
                push -= 1
            else:
                pop += 1
            state = _AFTER
    if push > 8:
        raise ValueError("JSON token pushes more than eight containers")
    bits = stack & ((1 << (2 * push)) - 1)
    effect = pop | (push << 8) | (bits << 16)
    return state, effect if effect < 2**31 else effect - 2**32


def _pieces(
    vocab: Vocab, lexer: list[list[int]], embedded: bool
) -> tuple[list[bytes], np.ndarray]:
    """Merge byte classes with identical transitions in every lexical state."""
    representatives: dict[tuple[int, ...], int] = {}
    translation = bytes(
        representatives.setdefault(column, i) for i, column in enumerate(zip(*lexer))
    )
    exclude = vocab.json_exclusions(embedded=embedded)
    ids = {b"": 0}
    classes = np.zeros(vocab.vocab_size, dtype=np.intp)
    for tid, raw in enumerate(vocab.decoded_tokens):
        if raw and tid not in exclude:
            classes[tid] = ids.setdefault(raw.translate(translation), len(ids))
    return list(ids), classes


def _suffixes(
    lexer: list[list[int]],
    state: int,
    pending: list[tuple[int, bytes]],
) -> tuple[int, dict[int, list[tuple[int, int, int]]]]:
    """Find the shortest suffix that resolves every stack-dependent piece."""
    suffixes = [0]
    for depth in range(1, 5):
        suffixes = [0] + [(s << 2) | f for s in suffixes for f in (1, 2)]
        size = 1 << (2 * depth)
        patches: dict[int, list[tuple[int, int, int]]] = {}
        for suffix in suffixes:
            visible = suffix if suffix < size // 4 else suffix | (_UNKNOWN * size)
            edits = []
            for i, piece in pending:
                result = _walk(lexer, state, visible, piece)
                if result is None:
                    break
                if result[0] >= 0:
                    edits.append((i, *result))
            else:
                patches[suffix] = edits
                continue
            break
        else:
            return size, patches
    raise ValueError("JSON token needs more than four parent frames")


@lru_cache(maxsize=4)
def _compile(vocab: Vocab, terminator: bytes) -> Plan:
    embedded = bool(terminator)
    lexer = _lexicon(terminator)
    pieces, classes = _pieces(vocab, lexer, embedded)
    buckets: dict[int, list[tuple[int, bytes]]] = {}
    for i, piece in enumerate(pieces[1:], 1):
        buckets.setdefault(piece[0], []).append((i, piece))

    stride = (vocab.vocab_size + 31) // 32
    masks = {bytes(stride * 4): 0}
    bases = []
    contexts = []
    defaults = []
    offsets = [0]
    tokens = []
    targets = []
    effects = []
    mask_ids = []
    for state, first_byte in enumerate(lexer):
        check_budget()
        destination = np.full(len(pieces), _INVALID, dtype=np.int32)
        effect = np.zeros(len(pieces), dtype=np.int32)
        pending = []
        initial_stack = 0 if state == _ROOT else _UNKNOWN
        for first, group in buckets.items():
            if first_byte[first] == _INVALID:
                continue
            for i, piece in group:
                transition = _walk(lexer, state, initial_stack, piece)
                if transition is None:
                    pending.append((i, piece))
                else:
                    destination[i], effect[i] = transition

        if pending or state == _AFTER:
            size, patches = _suffixes(lexer, state, pending)
        else:
            size, patches = 1, {0: []}
        bases.append(len(mask_ids))
        for suffix in range(size):
            contexts.append(size - 1 if suffix == 0 else 0)
            if suffix not in patches:
                # The two-bit address space has holes between legal suffixes.
                mask_ids.append(0)
                defaults.append(_INVALID)
                offsets.append(offsets[-1])
                continue

            edits = patches[suffix]
            for i, target, op in edits:
                destination[i] = target
                effect[i] = op
            dest = destination.take(classes)
            ops = effect.take(classes)
            for i, _, _ in edits:
                destination[i] = _INVALID
                effect[i] = 0

            valid = np.zeros(stride * 32, dtype=np.bool_)
            if not embedded and state == _AFTER and suffix == 0:
                # Stop at the first token boundary after the root close.
                dest.fill(_INVALID)
                ops.fill(0)
                valid[vocab.eos_id] = True
            else:
                valid[: vocab.vocab_size] = dest >= 0
            key = np.packbits(valid, bitorder="little").tobytes()
            mask_ids.append(masks.setdefault(key, len(masks)))
            default = (
                state
                if np.count_nonzero(dest == state) > vocab.vocab_size // 2
                else _INVALID
            )
            defaults.append(default)
            ids = np.flatnonzero((dest != default) | (ops != 0)).astype(np.int32)
            offsets.append(offsets[-1] + len(ids))
            tokens.append(ids)
            targets.append(dest[ids])
            effects.append(ops[ids])

    # Logical state numbers in the lexer become the base of each suffix table.
    remap = np.array([*bases, _INVALID], dtype=np.int32)
    return Plan(
        masks=np.frombuffer(b"".join(masks), dtype=np.int32).reshape(-1, stride).copy(),
        mask_ids=np.array(mask_ids, dtype=np.int32),
        offsets=np.array(offsets, dtype=np.int32),
        tokens=np.concatenate(tokens),
        targets=remap[np.concatenate(targets)],
        defaults=remap[defaults],
        effects=np.concatenate(effects),
        contexts=np.array(contexts, dtype=np.int32),
    )


def compile_json_object(vocab: Vocab) -> Plan:
    """Accept a top-level JSON object and expose EOS on completion."""
    return _compile(vocab, b"")


def compile_json_value(vocab: Vocab, *, terminator: bytes) -> Plan:
    """Hand off to state 1 after a root value and a two-byte delimiter."""
    if len(terminator) != 2 or terminator[0] in _WS + _DIGIT + b",]}.eE":
        raise ValueError("expected an unambiguous two-byte JSON delimiter")
    return _compile(vocab, terminator)
