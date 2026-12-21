# SPDX-License-Identifier: Apache-2.0
"""Native plans for bounded JSON response schemas and embedded values."""

from __future__ import annotations

import json
from array import array
from functools import lru_cache
from typing import Any

import numpy as np

from .compile_budget import check_budget
from .constraint_plan import Plan, Vocab, encode_bitmap_effect
from .json_plan import (
    _AFTER,
    _ARRAY,
    _COMMA,
    _END_ARRAY,
    _INVALID,
    _KEY,
    _OBJECT,
    _PUSH_ARRAY,
    _PUSH_OBJECT,
    _UNKNOWN,
    _VALUE,
    _lexicon,
)
from .schema_nodes import (
    SingleParameter,
    _Node,
    _ObjSpec,
    _build_bitmap_ext,
    _finalize_bitmap_guard,
    _pack_guarded_words,
    _step_bitmap_action,
)

_WS = b" \t\r\n"


def _space(node):
    node.edges.update(dict.fromkeys(_WS, node))
    return node


def _literal_tracked(start, name, bit, reachable, reserve=None):
    for char in name:
        raw = json.dumps(char, ensure_ascii=False)[1:-1].encode()
        if reserve:
            node = start
            for i, byte in enumerate(raw):
                if byte not in node.edges:
                    reserve(len(raw) - i)
                    break
                node = node.edges[byte]
        node = start
        for byte in raw:
            if byte not in node.edges:
                node.edges[byte] = _Node()
            node = node.edges[byte]
            reachable[node] = reachable.get(node, 0) | bit
        end = node
        if char == "/":
            if 92 not in start.edges:
                start.edges[92] = _Node()
            bs = start.edges[92]
            reachable[bs] = reachable.get(bs, 0) | bit
            if 47 not in bs.edges:
                bs.edges[47] = end
            elif bs.edges[47] is not end:
                raise ValueError("duplicate or ambiguous key")
        escaped = b"".join(
            b"\\u" + f"{unit:04x}".encode()
            for unit in np.frombuffer(char.encode("utf-16be"), dtype=">u2")
        )
        node = start
        for i, byte in enumerate(escaped):
            if reserve and byte not in node.edges:
                reserve(1)
            child = node.add(bytes([byte]), end if i + 1 == len(escaped) else None)
            if 97 <= byte <= 102:
                node.edges[byte - 32] = child
            reachable[child] = reachable.get(child, 0) | bit
            node = child
        start = end
    return start


def _literal_tracked_lex(start, name, lex_map, lexer, reserve=None):
    """Build a key trie while tracking exact JSON string lexer states per node."""
    for char in name:
        raw = json.dumps(char, ensure_ascii=False)[1:-1].encode()
        if reserve:
            node = start
            for i, byte in enumerate(raw):
                if byte not in node.edges:
                    reserve(len(raw) - i)
                    break
                node = node.edges[byte]
        node = start
        ls = lex_map[start]
        for byte in raw:
            nxt_ls = lexer[ls][byte]
            if byte not in node.edges:
                node.edges[byte] = _Node()
            node = node.edges[byte]
            lex_map[node] = nxt_ls
            ls = nxt_ls
        end = node
        if char == "/":
            bs_ls = lexer[lex_map[start]][92]
            if 92 not in start.edges:
                start.edges[92] = _Node()
            bs = start.edges[92]
            lex_map[bs] = bs_ls
            if 47 not in bs.edges:
                bs.edges[47] = end
            elif bs.edges[47] is not end:
                raise ValueError("duplicate or ambiguous key")
        escaped = b"".join(
            b"\\u" + f"{unit:04x}".encode()
            for unit in np.frombuffer(char.encode("utf-16be"), dtype=">u2")
        )
        node = start
        ls = lex_map[start]
        for i, byte in enumerate(escaped):
            nxt_ls = lexer[ls][byte]
            if reserve and byte not in node.edges:
                reserve(1)
            child = node.add(bytes([byte]), end if i + 1 == len(escaped) else None)
            if 97 <= byte <= 102:
                node.edges[byte - 32] = child
            lex_map[child] = nxt_ls
            node = child
            ls = nxt_ls
        start = end
    return start


def _literal(start, name, reserve=None):
    # One position per Unicode scalar, regardless of which JSON spelling
    # the model emits. A surrogate pair denotes one indivisible scalar.
    for char in name:
        raw = json.dumps(char, ensure_ascii=False)[1:-1].encode()
        if reserve:
            # Charge only new prefix edges. Multiple literals often share
            # both the plain and escaped spelling of the same prefix.
            node = start
            for i, byte in enumerate(raw):
                if byte not in node.edges:
                    reserve(len(raw) - i)
                    break
                node = node.edges[byte]
        end = start.add(raw)
        if char == "/":
            start.add(b"\\/", end)
        escaped = b"".join(
            b"\\u" + f"{unit:04x}".encode()
            for unit in np.frombuffer(char.encode("utf-16be"), dtype=">u2")
        )
        node = start
        for i, byte in enumerate(escaped):
            if reserve and byte not in node.edges:
                reserve(1)
            child = node.add(bytes([byte]), end if i + 1 == len(escaped) else None)
            if 97 <= byte <= 102:
                node.edges[byte - 32] = child
            node = child
        start = end
    return start


def _exclude_ids(vocab: Vocab, response: bool) -> frozenset[int]:
    return vocab.json_exclusions(embedded=not response)


@lru_cache(maxsize=4)
def _lexical_rows(vocab: Vocab, response: bool = True):
    """Compile string interiors once. Preserve original bytes after a quote."""
    lexer = _lexicon()
    representatives = {}
    translate = bytes(
        representatives.setdefault(col, i) for i, col in enumerate(zip(*lexer))
    )
    exclude = _exclude_ids(vocab, response)
    classes = np.zeros(vocab.vocab_size, np.int32)
    pieces = {b"": 0}
    for t, piece in enumerate(vocab.decoded_tokens):
        if t not in exclude and piece and b"\xff" not in piece:
            # After a close, the continuation might distinguish bytes
            # that have identical JSON lexical behavior (property names).
            key = piece if b'"' in piece[:-1] else piece.translate(translate)
            classes[t] = pieces.setdefault(key, len(pieces))

    rows = {}
    start = lexer[_VALUE][34]
    queue = [start]
    for source in queue:
        for target in lexer[source]:
            if target >= 0 and target != _AFTER and target not in queue:
                queue.append(target)
        dest = np.full(len(pieces), -1, np.int32)
        pending = {}
        for piece, i in pieces.items():
            if not piece:
                continue
            state = source
            for pos, byte in enumerate(piece):
                state = lexer[state][byte]
                if state < 0:
                    break
                if state == _AFTER and pos + 1 < len(piece):
                    pending[i] = piece[pos + 1 :]
                    state = -1
                    break
            dest[i] = state
        default = start if source == start else -1
        dest = dest[classes]
        selected = dest != default
        patch = []
        if pending:
            flags = np.zeros(len(pieces), np.bool_)
            flags[list(pending)] = True
            indices = np.flatnonzero(flags[classes])
            selected[indices] = True
        tokens = np.flatnonzero(selected).astype(np.int32)
        if pending:
            patch = [
                (offset, t, pending[classes[t]])
                for offset, t in zip(tokens.searchsorted(indices), indices, strict=True)
            ]
        rows[source] = (dest >= 0, tokens, dest[tokens], default, patch)
    return rows, len(lexer)


def _walk_extra(
    lexer: list[list[int]], state: int, stack: int, piece: bytes
) -> tuple[Any, ...] | None:
    """Step an embedded arbitrary-JSON piece, flagging exact root exit."""
    pop = push = 0
    for pos, c in enumerate(piece):
        state = lexer[state][c]
        if state >= 0:
            continue
        if state == _INVALID:
            return _INVALID, 0
        if state in (_PUSH_ARRAY, _PUSH_OBJECT):
            is_arr = state == _PUSH_ARRAY
            stack = (stack << 2) | (1 if is_arr else 2)
            push += 1
            state = _ARRAY if is_arr else _OBJECT
            continue
        frame = stack & 3
        if frame == _UNKNOWN:
            return None
        if state == _COMMA:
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
            if stack == 0:
                return ("exit", pop, pos)
    if push > 8:
        raise ValueError("JSON token pushes more than eight containers")
    bits = stack & ((1 << (2 * push)) - 1)
    effect = pop | (push << 8) | (bits << 16)
    return state, effect if effect < 2**31 else effect - 2**32


def _walk_extra_entry(
    lexer: list[list[int]], first_byte: int, rest: bytes, sentinel: int
) -> tuple[Any, ...] | None:
    """Walk from `{` or `[` entering an embedded arbitrary-JSON container."""
    is_arr = first_byte == 91
    state = _ARRAY if is_arr else _OBJECT
    stack = 1 if is_arr else 2
    push = 1
    for pos, c in enumerate(rest):
        state = lexer[state][c]
        if state >= 0:
            continue
        if state == _INVALID:
            return None
        if state in (_PUSH_ARRAY, _PUSH_OBJECT):
            arr = state == _PUSH_ARRAY
            stack = (stack << 2) | (1 if arr else 2)
            push += 1
            state = _ARRAY if arr else _OBJECT
            continue
        frame = stack & 3
        if state == _COMMA:
            if not frame:
                return None
            state = _VALUE if frame == 1 else _KEY
        else:
            if frame != (1 if state == _END_ARRAY else 2):
                return None
            stack >>= 2
            push -= 1
            state = _AFTER
            if stack == 0:
                return ("closed", rest[pos + 1 :])
    total_push = sentinel + push
    if total_push > 8:
        raise _Dynamic
    bits = stack & ((1 << (2 * push)) - 1)
    effect = (total_push << 8) | (bits << 16)
    return ("open", state, effect if effect < 2**31 else effect - 2**32)


def _suffixes_extra(
    lexer: list[list[int]],
    state: int,
    pending: list[tuple[int, bytes]],
):
    """Find the shortest stack suffix resolving every stack-dependent piece."""
    suffixes = [0]
    for depth in range(1, 5):
        suffixes = [0] + [(s << 2) | f for s in suffixes for f in (1, 2)]
        size = 1 << (2 * depth)
        patches: dict[int, list[tuple[int, int, int]]] = {}
        exits: dict[int, list[tuple[int, int, int]]] = {}
        for suffix in suffixes:
            visible = suffix if suffix < size // 4 else suffix | (_UNKNOWN * size)
            edits = []
            row_exits = []
            for i, piece in pending:
                result = _walk_extra(lexer, state, visible, piece)
                if result is None:
                    break
                if result[0] == "exit":
                    row_exits.append((i, result[1], result[2]))
                elif result[0] >= 0:
                    edits.append((i, result[0], result[1]))
            else:
                patches[suffix] = edits
                if row_exits:
                    exits[suffix] = row_exits
                continue
            break
        else:
            return size, patches, exits
    raise _Dynamic


@lru_cache(maxsize=4)
def _extra_json_base(vocab: Vocab, response: bool = True):
    """Precompile reusable embedded arbitrary-JSON tables for open objects."""
    lexer = _lexicon()
    representatives: dict[tuple[int, ...], int] = {}
    translation = bytes(
        representatives.setdefault(col, i) for i, col in enumerate(zip(*lexer))
    )
    exclude = _exclude_ids(vocab, response)
    ids = {b"": 0}
    classes = np.zeros(vocab.vocab_size, dtype=np.intp)
    class_tids: dict[int, list[int]] = {}
    for tid, raw in enumerate(vocab.decoded_tokens):
        if raw and tid not in exclude and b"\xff" not in raw:
            cid = ids.setdefault(raw.translate(translation), len(ids))
            classes[tid] = cid
            class_tids.setdefault(cid, []).append(tid)
    pieces = list(ids)
    buckets: dict[int, list[tuple[int, bytes]]] = {}
    for i, piece in enumerate(pieces[1:], 1):
        buckets.setdefault(piece[0], []).append((i, piece))

    stride = (vocab.vocab_size + 31) // 32
    masks = {bytes(stride * 4): 0}
    bases: list[int] = []
    contexts: list[int] = []
    defaults: list[int] = []
    offsets = [0]
    tokens_parts: list[np.ndarray] = []
    targets_parts: list[np.ndarray] = []
    effects_parts: list[np.ndarray] = []
    mask_ids: list[int] = []
    exit_patches: dict[int, list[tuple[int, int, bytes]]] = {}
    max_size = 1

    for state, first_byte in enumerate(lexer):
        destination = np.full(len(pieces), _INVALID, dtype=np.int32)
        effect = np.zeros(len(pieces), dtype=np.int32)
        pending = []
        for first, group in buckets.items():
            if first_byte[first] == _INVALID:
                continue
            for i, piece in group:
                transition = _walk_extra(lexer, state, _UNKNOWN, piece)
                if transition is None:
                    pending.append((i, piece))
                else:
                    destination[i], effect[i] = transition

        if pending or state == _AFTER:
            size, patches, exits = _suffixes_extra(lexer, state, pending)
        else:
            size, patches, exits = 1, {0: []}, {}
        max_size = max(max_size, size)
        bases.append(len(mask_ids))
        for suffix in range(size):
            row_idx = len(mask_ids)
            contexts.append(size - 1 if suffix == 0 else 0)
            if suffix not in patches or (suffix == 0 and state != _AFTER and size > 1):
                mask_ids.append(0)
                defaults.append(_INVALID)
                offsets.append(offsets[-1])
                continue
            if state == _AFTER and suffix == 0:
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
            valid[: vocab.vocab_size] = dest >= 0
            key = np.packbits(valid, bitorder="little").tobytes()
            mask_ids.append(masks.setdefault(key, len(masks)))
            default = (
                state
                if np.count_nonzero(dest == state) > vocab.vocab_size // 2
                else _INVALID
            )
            defaults.append(default)
            tids = np.flatnonzero((dest != default) | (ops != 0)).astype(np.int32)
            offsets.append(offsets[-1] + len(tids))
            tokens_parts.append(tids)
            targets_parts.append(dest[tids])
            effects_parts.append(ops[tids])

            row_exits = exits.get(suffix)
            if row_exits:
                ep: list[tuple[int, int, bytes]] = []
                for cid, pop_frames, pos in row_exits:
                    for tid in class_tids[cid]:
                        ep.append((tid, pop_frames, vocab.decoded_tokens[tid][pos + 1 :]))
                exit_patches[row_idx] = ep

    remap = np.array([*bases, _INVALID], dtype=np.int32)
    sentinel = (max_size.bit_length() - 1) // 2
    mask_arr = np.frombuffer(b"".join(masks), dtype=np.int32).reshape(-1, stride).copy()
    tok_arr = (
        np.concatenate(tokens_parts) if tokens_parts else np.empty(0, dtype=np.int32)
    )
    tgt_arr = (
        remap[np.concatenate(targets_parts)]
        if targets_parts
        else np.empty(0, dtype=np.int32)
    )
    eff_arr = (
        np.concatenate(effects_parts) if effects_parts else np.empty(0, dtype=np.int32)
    )
    return {
        "lexer": lexer,
        "sentinel": sentinel,
        "bases": bases,
        "after_zero_row": bases[_AFTER],
        "masks": mask_arr,
        "mask_ids": np.asarray(mask_ids, dtype=np.int32),
        "offsets": np.asarray(offsets, dtype=np.int32),
        "tokens": tok_arr,
        "targets": tgt_arr,
        "defaults": remap[defaults],
        "effects": eff_arr,
        "contexts": np.asarray(contexts, dtype=np.int32),
        "exit_patches": exit_patches,
    }


def _compile(vocab: Vocab, entry, end, base=None, text_nodes=(), *, bounded=False):
    # Property names share the whole suffix, including transitions inside
    # tokens that cross the property, value and closing brace boundaries.
    states = {} if base is None else dict(base[1])
    states[entry] = initial = len(states)
    queue = [entry]
    masks = {}
    ids = []
    tokens = array("i")
    targets = array("i")
    sparse_masks = {}
    offsets = [0]
    defaults = []
    full = np.zeros(((vocab.vocab_size + 31) // 32) * 32, np.uint8)
    exclude = _exclude_ids(vocab, True)

    def intern(node):
        if node not in states:
            states[node] = len(states)
            queue.append(node)
        return states[node]

    def walk(node, trie, row):
        for byte in (
            node.edges if len(node.edges) < len(trie.children) else trie.children
        ):
            child = trie.children.get(byte)
            target = node.edges.get(byte)
            if target is None or child is None:
                continue
            for token in child.token_ids:
                if token not in exclude:
                    row[token] = intern(target)
            if child.children:
                walk(target, child, row)

    for node in queue:
        check_budget()
        mask_id = None
        row = {}
        default = -1
        if node is end:
            full.fill(0)
            full[vocab.eos_id] = 1
        elif node in text_nodes:
            source, group = text_nodes[node]
            rows, count = _lexical_rows(vocab, True)
            mask, indices, dests, base_default, patch = rows[source]
            table = np.full(count + 1, -1, np.int32)
            for code, target in group.items():
                table[code] = intern(target)
            mapped = table[dests]
            default = int(table[base_default])
            full[: vocab.vocab_size] = mask
            for offset, token, suffix in patch:
                target = group[_AFTER]
                for byte in suffix:
                    target = target.edges.get(byte)
                    if target is None:
                        break
                if target is not None:
                    mapped[offset] = intern(target)
                    full[token] = 1
            tokens.frombytes(indices.tobytes())
            targets.frombytes(mapped.tobytes())
        else:
            walk(node, vocab.byte_trie_root, row)
        if len(row) > vocab.vocab_size // 2:
            dest = np.full(vocab.vocab_size, -1, np.int32)
            dest[list(row)] = list(row.values())
            if np.count_nonzero(dest == states[node]) > vocab.vocab_size // 2:
                default = states[node]
            full[: vocab.vocab_size] = dest >= 0
            edits = np.flatnonzero(dest != default)
            tokens.extend(edits)
            targets.extend(dest[edits])
        elif row:
            # Escaped key prefixes share small supports across continuations.
            # Pack each distinct support once, independently of its targets.
            key = tuple(sorted(row))
            tokens.extend(key)
            targets.extend(map(row.__getitem__, key))
            mask_id = sparse_masks.get(key)
            if mask_id is None:
                full.fill(0)
                full[list(key)] = 1
                packed = np.packbits(full, bitorder="little").tobytes()
                mask_id = sparse_masks[key] = masks.setdefault(packed, len(masks))
        elif node is not end and node not in text_nodes:
            full.fill(0)
        offsets.append(len(tokens))
        defaults.append(default)
        if mask_id is None:
            packed = np.packbits(full, bitorder="little").tobytes()
            mask_id = masks.setdefault(packed, len(masks))
        ids.append(mask_id)
        if bounded and (len(tokens) > 2**21 or len(masks) > 512):
            raise _Dynamic
    mask_data = np.frombuffer(b"".join(masks), np.int32).reshape(len(masks), -1)
    ids, offsets, tokens, targets, defaults = (
        np.asarray(x, np.int32) for x in (ids, offsets, tokens, targets, defaults)
    )
    if base is not None:
        plan = base[0]
        mask_data = np.concatenate((plan.masks, mask_data))
        ids = np.concatenate((plan.mask_ids, ids + len(plan.masks)))
        offsets = np.concatenate((plan.offsets, offsets[1:] + len(plan.tokens)))
        tokens = np.concatenate((plan.tokens, tokens))
        targets = np.concatenate((plan.targets, targets))
        defaults = np.concatenate((plan.defaults, defaults))
    return Plan(
        mask_data, ids, offsets, tokens, targets, defaults, initial=initial
    ), states


def _text_state(trailing, text_nodes):
    lexer = _lexicon()
    text = lexer[_VALUE][34]
    nodes = {text: _Node(), _AFTER: trailing}
    queue = [text]
    for state in queue:
        for byte, nxt in enumerate(lexer[state]):
            if nxt < 0:
                continue
            if nxt not in nodes:
                nodes[nxt] = _Node()
                queue.append(nxt)
            nodes[state].edges[byte] = nodes[nxt]
    for code, node in nodes.items():
        if code != _AFTER:
            text_nodes[node] = (code, nodes)
    return nodes[text], nodes


@lru_cache(maxsize=2)
def _string_body(vocab):
    entry = _space(_Node())
    trailing = _space(_Node())
    text_nodes = {}
    entry.edges[34], _ = _text_state(trailing, text_nodes)
    end = _space(trailing.add(b"}"))
    return _compile(vocab, entry, end, text_nodes=text_nodes), entry, trailing, end


def compile_field(vocab: Vocab, layout: SingleParameter) -> Plan:
    if layout.raw:
        base, value, trailing, end = _string_body(vocab)
        if layout.constants or layout.numeric:
            # The entry and tail are shared across requests. Never mutate
            # their lexical transitions when a field admits a union.
            text = value.edges[34]
            value = _space(_Node())
            value.edges[34] = text
    else:
        base = None
        trailing = _space(_Node())
        end = _space(trailing.add(b"}"))
        value = _space(_Node())
        for raw in layout.strings:
            _literal(value.add(b'"'), raw.decode()).add(b'"', trailing)
    if layout.constants or layout.numeric:
        layout.bind_scalars(value, trailing)
    entry = _space(_Node())
    obj = _space(entry.add(b"{"))
    if not layout.required:
        obj.add(b"}", end)
    if layout.name is not None:
        leaf = _literal(obj.add(b'"'), layout.name.decode())
        _space(leaf.add(b'"')).add(b":", value)
    return _compile(vocab, entry, end, base)[0]


class _Dynamic(Exception):
    """The schema requires the incremental cursor."""


def _is_any_json(rule, *, nested=False) -> str | None:
    """Classify unrestricted arbitrary JSON value / object / array rules."""
    entries = getattr(rule, "entries", None)
    if not entries:
        return None
    if len(entries) == 6:
        by_kind = {k: d for k, d in entries}
        if (
            len(by_kind) == 6
            and by_kind.get("string") is None
            and by_kind.get("number") is None
            and by_kind.get("boolean") is None
            and by_kind.get("null") is None
        ):
            obj_d = by_kind.get("object")
            arr_d = by_kind.get("array")
            if (
                obj_d is not None
                and not obj_d.names
                and obj_d.possible == 0
                and obj_d.required == 0
                and obj_d.extra is rule
                and arr_d is not None
                and arr_d[0] == ()
                and arr_d[1] is rule
                and arr_d[2] == 0
                and arr_d[3] is None
            ):
                return "any"
        return None
    if not nested and len(entries) == 1:
        kind, data = entries[0]
        if (
            kind == "object"
            and not data.names
            and data.possible == 0
            and data.required == 0
            and data.extra is not None
            and data.extra is not rule
            and _is_any_json(data.extra, nested=True) == "any"
        ):
            return "object"
        if (
            kind == "array"
            and data[0] == ()
            and data[2] == 0
            and data[3] is None
            and data[1] is not None
            and data[1] is not rule
            and _is_any_json(data[1], nested=True) == "any"
        ):
            return "array"
    return None


def _collect_trie_tokens(trie_node, exclude, out: list[int]) -> None:
    for tok in trie_node.token_ids:
        if tok not in exclude:
            out.append(tok)
    for child in trie_node.children.values():
        _collect_trie_tokens(child, exclude, out)


def _walk_bytes_bitmap(
    start_node: _Node,
    suffix: bytes,
    *,
    m0: int = 0,
    m1: int = 0,
    newly_open: frozenset[int] = frozenset(),
    set_bits: int = 0,
    cleared: int = 0,
    start_kz: int = 0,
    overlay_nodes: dict | None = None,
    dead_leaves: set | None = None,
    extra_hooks: dict | None = None,
    lexer: list[list[int]] | None = None,
    sentinel: int = 0,
):
    """Walk an explicit byte suffix from start_node, handling overlays and hooks.

    Returns either:
      - None (rejected)
      - ("node", target_node, guard_tuple, (cleared, set_bits))
      - ("extra", hook_tail, lexer_state, stack_effect)
    """
    cur = start_node
    i = 0
    n = len(suffix)
    while i < n:
        byte = suffix[i]
        if extra_hooks and cur in extra_hooks and byte in extra_hooks[cur][0]:
            _, hook_after = extra_hooks[cur]
            if m0 or m1 or set_bits or cleared or newly_open:
                raise _Dynamic
            res = _walk_extra_entry(lexer, byte, suffix[i + 1 :], sentinel)
            if res is None:
                return None
            if res[0] == "open":
                return ("extra", hook_after, res[1], res[2])
            cur = hook_after
            suffix = res[1]
            i = 0
            n = len(suffix)
            continue
        nxt_node = cur.edges.get(byte)
        act = cur.actions.get(byte) if cur.actions is not None and nxt_node is not None else None
        if nxt_node is None and overlay_nodes and cur in overlay_nodes:
            if byte == 34 and dead_leaves and cur in dead_leaves:
                return None
            lex_s, group, _ = overlay_nodes[cur]
            nxt_ls = lexer[lex_s][byte]
            if nxt_ls < 0:
                return None
            nxt_node = group[nxt_ls]
        if nxt_node is None:
            return None
        stepped = _step_bitmap_action(
            act, m0, m1, newly_open, set_bits, cleared, start_kz
        )
        if stepped is None:
            return None
        m0, m1, newly_open, set_bits, cleared = stepped
        cur = nxt_node
        i += 1
    g = _finalize_bitmap_guard(cur, m0, m1, newly_open, set_bits, start_kz)
    if g is None:
        return None
    return ("node", cur, g, (cleared, set_bits))


def _walk_trie_general(
    cur: _Node,
    trie,
    *,
    row_out: dict[int, tuple[int, int, int]],
    exclude: frozenset[int],
    overlay_nodes: dict,
    dead_leaves: set,
    extra_hooks: dict,
    extra_targets: dict,
    lexer: list[list[int]],
    sentinel: int,
    intern,
    intern_guard,
    intern_effect,
    m0: int,
    m1: int,
    newly_open: frozenset[int],
    set_bits: int,
    cleared: int,
    kz: int,
) -> None:
    """Unified trie walker handling normal edges, overlay fallthrough, and extra hooks."""
    if cur in overlay_nodes:
        cur_lex, group, _ = overlay_nodes[cur]
        actions = cur.actions
        for byte, child in trie.children.items():
            if byte in cur.edges:
                target = cur.edges[byte]
                if extra_hooks and cur in extra_hooks and byte in extra_hooks[cur][0]:
                    continue
                act = actions.get(byte) if actions is not None else None
                nxt = _step_bitmap_action(
                    act, m0, m1, newly_open, set_bits, cleared, kz
                )
                if nxt is None:
                    continue
                nm0, nm1, nopen, nset, nclr = nxt
                if child.token_ids:
                    g = _finalize_bitmap_guard(target, nm0, nm1, nopen, nset, kz)
                    if g is not None:
                        gid = intern_guard(g)
                        eid = intern_effect((nclr, nset))
                        tgt = intern(target)
                        for tok in child.token_ids:
                            if tok not in exclude:
                                row_out[tok] = (tgt, gid, eid)
                if child.children:
                    _walk_trie_general(
                        target,
                        child,
                        row_out=row_out,
                        exclude=exclude,
                        overlay_nodes=overlay_nodes,
                        dead_leaves=dead_leaves,
                        extra_hooks=extra_hooks,
                        extra_targets=extra_targets,
                        lexer=lexer,
                        sentinel=sentinel,
                        intern=intern,
                        intern_guard=intern_guard,
                        intern_effect=intern_effect,
                        m0=nm0,
                        m1=nm1,
                        newly_open=nopen,
                        set_bits=nset,
                        cleared=nclr,
                        kz=kz,
                    )
            else:
                if byte == 34 and cur in dead_leaves:
                    continue
                nxt_ls = lexer[cur_lex][byte]
                if nxt_ls < 0:
                    continue
                target = group[nxt_ls]
                if child.token_ids:
                    g = _finalize_bitmap_guard(target, m0, m1, newly_open, set_bits, kz)
                    if g is not None:
                        gid = intern_guard(g)
                        eid = intern_effect((cleared, set_bits))
                        tgt = intern(target)
                        for tok in child.token_ids:
                            if tok not in exclude:
                                row_out[tok] = (tgt, gid, eid)
                if child.children:
                    _walk_trie_general(
                        target,
                        child,
                        row_out=row_out,
                        exclude=exclude,
                        overlay_nodes=overlay_nodes,
                        dead_leaves=dead_leaves,
                        extra_hooks=extra_hooks,
                        extra_targets=extra_targets,
                        lexer=lexer,
                        sentinel=sentinel,
                        intern=intern,
                        intern_guard=intern_guard,
                        intern_effect=intern_effect,
                        m0=m0,
                        m1=m1,
                        newly_open=newly_open,
                        set_bits=set_bits,
                        cleared=cleared,
                        kz=kz,
                    )
        return

    actions = cur.actions
    for byte in cur.edges if len(cur.edges) < len(trie.children) else trie.children:
        child = trie.children.get(byte)
        target = cur.edges.get(byte)
        if target is None or child is None:
            continue
        if extra_hooks and cur in extra_hooks and byte in extra_hooks[cur][0]:
            continue
        act = actions.get(byte) if actions is not None else None
        nxt = _step_bitmap_action(act, m0, m1, newly_open, set_bits, cleared, kz)
        if nxt is None:
            continue
        nm0, nm1, nopen, nset, nclr = nxt
        if child.token_ids:
            g = _finalize_bitmap_guard(target, nm0, nm1, nopen, nset, kz)
            if g is not None:
                gid = intern_guard(g)
                eid = intern_effect((nclr, nset))
                tgt = intern(target)
                for tok in child.token_ids:
                    if tok not in exclude:
                        row_out[tok] = (tgt, gid, eid)
        if child.children:
            _walk_trie_general(
                target,
                child,
                row_out=row_out,
                exclude=exclude,
                overlay_nodes=overlay_nodes,
                dead_leaves=dead_leaves,
                extra_hooks=extra_hooks,
                extra_targets=extra_targets,
                lexer=lexer,
                sentinel=sentinel,
                intern=intern,
                intern_guard=intern_guard,
                intern_effect=intern_effect,
                m0=nm0,
                m1=nm1,
                newly_open=nopen,
                set_bits=nset,
                cleared=nclr,
                kz=kz,
            )
    if extra_hooks and cur in extra_hooks:
        allowed_opens, hook_after = extra_hooks[cur]
        for byte in allowed_opens:
            child = trie.children.get(byte)
            if child is None:
                continue
            if m0 or m1 or set_bits or cleared or newly_open:
                raise _Dynamic
            _walk_extra_trie_branch(
                byte,
                child,
                hook_after,
                exclude,
                overlay_nodes,
                dead_leaves,
                lexer,
                sentinel,
                row_out,
                intern,
                intern_guard,
                intern_effect,
                extra_hooks,
                extra_targets,
            )


def _walk_extra_trie_branch(
    first_byte: int,
    first_child,
    hook_after: _Node,
    exclude: frozenset[int],
    overlay_nodes: dict,
    dead_leaves: set,
    lexer: list[list[int]],
    sentinel: int,
    row_out: dict[int, tuple[int, int, int]],
    intern,
    intern_guard,
    intern_effect,
    extra_hooks: dict,
    extra_targets: dict,
) -> None:
    """Walk all trie tokens starting at `{` or `[` entering embedded JSON."""
    is_arr = first_byte == 91
    init_state = _ARRAY if is_arr else _OBJECT
    init_stack = 1 if is_arr else 2

    def dfs(trie, state: int, stack: int, push: int):
        if trie.token_ids:
            total_push = sentinel + push
            if total_push > 8:
                raise _Dynamic
            bits = stack & ((1 << (2 * push)) - 1)
            eff = (total_push << 8) | (bits << 16)
            eff_i32 = eff if eff < 2**31 else eff - 2**32
            tgt = extra_targets[hook_after][state]
            for tok in trie.token_ids:
                if tok not in exclude:
                    row_out[tok] = (tgt, -1, eff_i32)
        for byte, child in trie.children.items():
            ns = lexer[state][byte]
            if ns >= 0:
                dfs(child, ns, stack, push)
                continue
            if ns == _INVALID:
                continue
            if ns in (_PUSH_ARRAY, _PUSH_OBJECT):
                arr = ns == _PUSH_ARRAY
                dfs(
                    child,
                    _ARRAY if arr else _OBJECT,
                    (stack << 2) | (1 if arr else 2),
                    push + 1,
                )
                continue
            frame = stack & 3
            if ns == _COMMA:
                if not frame:
                    continue
                dfs(child, _VALUE if frame == 1 else _KEY, stack, push)
            else:
                if frame != (1 if ns == _END_ARRAY else 2):
                    continue
                nstack = stack >> 2
                npush = push - 1
                if nstack == 0:
                    if child.token_ids:
                        g = _finalize_bitmap_guard(
                            hook_after, 0, 0, frozenset(), 0, 0
                        )
                        if g is not None:
                            gid = intern_guard(g)
                            tgt = intern(hook_after)
                            for tok in child.token_ids:
                                if tok not in exclude:
                                    row_out[tok] = (tgt, gid, 0)
                    if child.children:
                        _walk_trie_general(
                            hook_after,
                            child,
                            row_out=row_out,
                            exclude=exclude,
                            overlay_nodes=overlay_nodes,
                            dead_leaves=dead_leaves,
                            extra_hooks=extra_hooks,
                            extra_targets=extra_targets,
                            lexer=lexer,
                            sentinel=sentinel,
                            intern=intern,
                            intern_guard=intern_guard,
                            intern_effect=intern_effect,
                            m0=0,
                            m1=0,
                            newly_open=frozenset(),
                            set_bits=0,
                            cleared=0,
                            kz=0,
                        )
                else:
                    dfs(child, _AFTER, nstack, npush)

    dfs(first_child, init_state, init_stack, 1)


def _compile_text_row(
    vocab: Vocab,
    source: int,
    group: dict[int, _Node],
    *,
    response: bool,
    intern,
    intern_guard,
    intern_effect,
    overlay_nodes: dict | None = None,
    dead_leaves: set | None = None,
    extra_hooks: dict | None = None,
    extra_targets: dict | None = None,
    lexer: list[list[int]] | None = None,
    sentinel: int = 0,
):
    """Build one dense lexical row for a JSON string state."""
    rows, count = _lexical_rows(vocab, response)
    mask, indices, dests, base_default, patch = rows[source]
    table = np.full(count + 1, -1, np.int32)
    for code, target in group.items():
        table[code] = intern(target)
    mapped = table[dests]
    default = int(table[base_default])
    eff_arr = np.zeros(len(indices), dtype=np.int32)
    eg_arr = np.full(len(indices), -1, dtype=np.int32)
    full_row = np.zeros(((vocab.vocab_size + 31) // 32) * 32, np.uint8)
    full_row[: vocab.vocab_size] = mask
    guarded_list: list[tuple[int, int]] = []
    after_node = group[_AFTER]
    if lexer is None and (overlay_nodes or extra_hooks):
        lexer = _lexicon()
    for offset, token, suffix in patch:
        res = _walk_bytes_bitmap(
            after_node,
            suffix,
            overlay_nodes=overlay_nodes,
            dead_leaves=dead_leaves,
            extra_hooks=extra_hooks,
            lexer=lexer,
            sentinel=sentinel,
        )
        if res is None:
            continue
        if res[0] == "extra":
            _, hook_after, ls, stack_eff = res
            mapped[offset] = extra_targets[hook_after][ls]
            eg_arr[offset] = -1
            eff_arr[offset] = stack_eff
            full_row[token] = 1
            continue
        _, cur, g, eff = res
        mapped[offset] = intern(cur)
        gid = intern_guard(g)
        eid = intern_effect(eff)
        eg_arr[offset] = gid
        eff_arr[offset] = eid
        if gid < 0:
            full_row[token] = 1
        else:
            full_row[token] = 0
            guarded_list.append((int(token), gid))
    return full_row, indices, mapped, eff_arr, eg_arr, default, guarded_list


def _compile_overlay_row(
    vocab: Vocab,
    node: _Node,
    source: int,
    group: dict[int, _Node],
    override_bytes: frozenset[int],
    *,
    response: bool,
    exclude: frozenset[int],
    overlay_nodes: dict,
    dead_leaves: set,
    intern,
    intern_guard,
    intern_effect,
    extra_hooks: dict | None = None,
    extra_targets: dict | None = None,
    lexer: list[list[int]] | None = None,
    sentinel: int = 0,
):
    """Build a row for an open-object key trie node that falls through to extra_text."""
    if lexer is None:
        lexer = _lexicon()
    full_row, base_idx, base_tgt, base_eff, base_eg, default, base_guarded = (
        _compile_text_row(
            vocab,
            source,
            group,
            response=response,
            intern=intern,
            intern_guard=intern_guard,
            intern_effect=intern_effect,
            overlay_nodes=overlay_nodes,
            dead_leaves=dead_leaves,
            extra_hooks=extra_hooks,
            extra_targets=extra_targets,
            lexer=lexer,
            sentinel=sentinel,
        )
    )

    overridden: dict[int, tuple[int, int, int]] = {}
    touched: list[int] = []
    root_children = vocab.byte_trie_root.children
    for b in override_bytes:
        child = root_children.get(b)
        if child is not None:
            _collect_trie_tokens(child, exclude, touched)
    # A single popular first byte can fan out to most of the vocabulary.
    check_budget(1 + len(touched) // 2 + len(base_idx) // 64)
    for t in touched:
        overridden[t] = (-1, -1, 0)

    actions = node.actions
    kz = node.known_zero
    eh = extra_hooks or {}
    et = extra_targets or {}
    for byte in override_bytes:
        child = root_children.get(byte)
        if child is None:
            continue
        if byte in node.edges:
            target = node.edges[byte]
            act = actions.get(byte) if actions is not None else None
            nxt = _step_bitmap_action(act, 0, 0, frozenset(), 0, 0, kz)
            if nxt is None:
                continue
            nm0, nm1, nopen, nset, nclr = nxt
            if child.token_ids:
                g = _finalize_bitmap_guard(target, nm0, nm1, nopen, nset, kz)
                if g is not None:
                    gid = intern_guard(g)
                    eid = intern_effect((nclr, nset))
                    tgt = intern(target)
                    for tok in child.token_ids:
                        if tok not in exclude:
                            overridden[tok] = (tgt, gid, eid)
            if child.children:
                _walk_trie_general(
                    target,
                    child,
                    row_out=overridden,
                    exclude=exclude,
                    overlay_nodes=overlay_nodes,
                    dead_leaves=dead_leaves,
                    extra_hooks=eh,
                    extra_targets=et,
                    lexer=lexer,
                    sentinel=sentinel,
                    intern=intern,
                    intern_guard=intern_guard,
                    intern_effect=intern_effect,
                    m0=nm0,
                    m1=nm1,
                    newly_open=nopen,
                    set_bits=nset,
                    cleared=nclr,
                    kz=kz,
                )

    if not overridden:
        return full_row, base_idx, base_tgt, base_eff, base_eg, default, base_guarded

    base_map: dict[int, tuple[int, int, int]] = {}
    for i in range(len(base_idx)):
        t = int(base_idx[i])
        base_map[t] = (int(base_tgt[i]), int(base_eg[i]), int(base_eff[i]))
    guarded_map: dict[int, int] = dict(base_guarded)

    for tok, (tgt, gid, eid) in overridden.items():
        if tgt < 0:
            full_row[tok] = 0
            guarded_map.pop(tok, None)
            if default >= 0:
                base_map[tok] = (-1, -1, 0)
            else:
                base_map.pop(tok, None)
        else:
            if gid < 0:
                full_row[tok] = 1
                guarded_map.pop(tok, None)
            else:
                full_row[tok] = 0
                guarded_map[tok] = gid
            if tgt == default and gid < 0 and eid == 0:
                base_map.pop(tok, None)
            else:
                base_map[tok] = (tgt, gid, eid)

    sorted_toks = sorted(base_map)
    n_e = len(sorted_toks)
    idx_out = np.asarray(sorted_toks, dtype=np.int32)
    tgt_out = np.empty(n_e, dtype=np.int32)
    eg_out = np.empty(n_e, dtype=np.int32)
    eff_out = np.empty(n_e, dtype=np.int32)
    for i, t in enumerate(sorted_toks):
        tgt_out[i], eg_out[i], eff_out[i] = base_map[t]
    return (
        full_row,
        idx_out,
        tgt_out,
        eff_out,
        eg_out,
        default,
        list(guarded_map.items()),
    )


def _compile_bitmap(
    vocab: Vocab,
    entry,
    end,
    text_nodes=(),
    *,
    overlay_nodes=None,
    dead_leaves=None,
    extra_hooks=None,
    eos_nodes=None,
    response: bool = True,
    bounded: bool = False,
):
    overlay_nodes = overlay_nodes or {}
    dead_leaves = dead_leaves or set()
    extra_hooks = extra_hooks or {}
    eos_nodes = eos_nodes or set()

    states = {entry: 0}
    queue = [entry]
    masks = {}
    ids = []
    tokens_parts: list[np.ndarray] = []
    targets_parts: list[np.ndarray] = []
    effects_parts: list[np.ndarray] = []
    eg_parts: list[np.ndarray] = []
    edge_count = 0
    sparse_masks = {}
    offsets = [0]
    defaults = []
    g_offsets = [0]
    g_words: list[int] = []
    g_bits: list[int] = []
    g_guards: list[int] = []
    guard_map: dict[tuple[int, int, int], int] = {}
    effect_map: dict[tuple[int, int], int] = {}
    stride = (vocab.vocab_size + 31) // 32
    full = np.zeros(stride * 32, np.uint8)
    exclude = _exclude_ids(vocab, response)

    extra_base = _extra_json_base(vocab, response) if extra_hooks else None
    sentinel = extra_base["sentinel"] if extra_base is not None else 0
    lexer = (
        extra_base["lexer"]
        if extra_base is not None
        else (_lexicon() if overlay_nodes else None)
    )
    unique_hook_afters: list[_Node] = []
    if extra_hooks:
        seen_ha: set[_Node] = set()
        for _, ha in extra_hooks.values():
            if ha not in seen_ha:
                seen_ha.add(ha)
                unique_hook_afters.append(ha)
    n_extra_states = len(extra_base["mask_ids"]) if extra_base is not None else 0
    extra_targets: dict[_Node, list[int]] = {}
    if extra_base is not None:
        for h_idx, ha in enumerate(unique_hook_afters):
            extra_targets[ha] = [
                -(2 + h_idx * n_extra_states + b) for b in extra_base["bases"]
            ]

    def intern(node):
        if node not in states:
            states[node] = len(states)
            queue.append(node)
        return states[node]

    def intern_guard(g: tuple[int, int, int]) -> int:
        if g == (0, 0, 0):
            return -1
        gid = guard_map.get(g)
        if gid is None:
            gid = len(guard_map)
            guard_map[g] = gid
        return gid

    def intern_effect(eff: tuple[int, int]) -> int:
        if eff == (0, 0):
            return 0
        eidx = effect_map.get(eff)
        if eidx is None:
            eidx = len(effect_map)
            effect_map[eff] = eidx
        return encode_bitmap_effect(eidx)

    def emit_outer_node(node: _Node) -> None:
        nonlocal edge_count
        check_budget()
        mask_id = None
        row: dict[int, tuple[int, int, int]] = {}
        default = -1
        guarded_list: list[tuple[int, int]] = []
        if node is end:
            full.fill(0)
            full[vocab.eos_id] = 1
        elif node in text_nodes:
            source, group = text_nodes[node]
            full_row, idx_a, tgt_a, eff_a, eg_a, default, guarded_list = (
                _compile_text_row(
                    vocab,
                    source,
                    group,
                    response=response,
                    intern=intern,
                    intern_guard=intern_guard,
                    intern_effect=intern_effect,
                    overlay_nodes=overlay_nodes,
                    dead_leaves=dead_leaves,
                    extra_hooks=extra_hooks,
                    extra_targets=extra_targets,
                    lexer=lexer,
                    sentinel=sentinel,
                )
            )
            full[:] = full_row
            if len(idx_a):
                tokens_parts.append(idx_a)
                targets_parts.append(tgt_a)
                effects_parts.append(eff_a)
                eg_parts.append(eg_a)
                edge_count += len(idx_a)
        elif node in overlay_nodes:
            source, group, override_bytes = overlay_nodes[node]
            full_row, idx_a, tgt_a, eff_a, eg_a, default, guarded_list = (
                _compile_overlay_row(
                    vocab,
                    node,
                    source,
                    group,
                    override_bytes,
                    response=response,
                    exclude=exclude,
                    overlay_nodes=overlay_nodes,
                    dead_leaves=dead_leaves,
                    intern=intern,
                    intern_guard=intern_guard,
                    intern_effect=intern_effect,
                    extra_hooks=extra_hooks,
                    extra_targets=extra_targets,
                    lexer=lexer,
                    sentinel=sentinel,
                )
            )
            full[:] = full_row
            if len(idx_a):
                tokens_parts.append(idx_a)
                targets_parts.append(tgt_a)
                effects_parts.append(eff_a)
                eg_parts.append(eg_a)
                edge_count += len(idx_a)
        else:
            _walk_trie_general(
                node,
                vocab.byte_trie_root,
                row_out=row,
                exclude=exclude,
                overlay_nodes=overlay_nodes,
                dead_leaves=dead_leaves,
                extra_hooks=extra_hooks,
                extra_targets=extra_targets,
                lexer=lexer,
                sentinel=sentinel,
                intern=intern,
                intern_guard=intern_guard,
                intern_effect=intern_effect,
                m0=0,
                m1=0,
                newly_open=frozenset(),
                set_bits=0,
                cleared=0,
                kz=node.known_zero,
            )
            if row:
                sorted_toks = sorted(row)
                n_e = len(sorted_toks)
                idx_a = np.asarray(sorted_toks, dtype=np.int32)
                tgt_a = np.empty(n_e, dtype=np.int32)
                eg_a = np.empty(n_e, dtype=np.int32)
                eff_a = np.empty(n_e, dtype=np.int32)
                base_toks = []
                for i, t in enumerate(sorted_toks):
                    tgt, gid, eid = row[t]
                    tgt_a[i] = tgt
                    eg_a[i] = gid
                    eff_a[i] = eid
                    if gid < 0:
                        base_toks.append(t)
                    else:
                        guarded_list.append((t, gid))
                tokens_parts.append(idx_a)
                targets_parts.append(tgt_a)
                effects_parts.append(eff_a)
                eg_parts.append(eg_a)
                edge_count += n_e
                has_eos = node in eos_nodes
                key = (*base_toks, vocab.eos_id) if has_eos else tuple(base_toks)
                mask_id = sparse_masks.get(key)
                if mask_id is None:
                    full.fill(0)
                    if base_toks:
                        full[base_toks] = 1
                    if has_eos:
                        full[vocab.eos_id] = 1
                    packed = np.packbits(full, bitorder="little").tobytes()
                    mask_id = sparse_masks[key] = masks.setdefault(packed, len(masks))
            else:
                full.fill(0)
                if node in eos_nodes:
                    full[vocab.eos_id] = 1
        if guarded_list:
            rw, rb, rg = _pack_guarded_words(guarded_list)
            g_words.extend(rw)
            g_bits.extend(rb)
            g_guards.extend(rg)
        g_offsets.append(len(g_words))
        offsets.append(edge_count)
        defaults.append(default)
        if mask_id is None:
            packed = np.packbits(full, bitorder="little").tobytes()
            mask_id = masks.setdefault(packed, len(masks))
        ids.append(mask_id)
        if bounded and (edge_count > 2**21 or len(masks) > 768):
            raise _Dynamic

    q_pos = 0
    while q_pos < len(queue):
        emit_outer_node(queue[q_pos])
        q_pos += 1

    extra_patched_rows: list[dict[int, Any]] = []
    if extra_base is not None:

        def _resolve_exit_suffix(ha: _Node, pop_frames: int, suffix: bytes):
            pop_total = pop_frames + sentinel
            res = _walk_bytes_bitmap(
                ha,
                suffix,
                overlay_nodes=overlay_nodes,
                dead_leaves=dead_leaves,
                extra_hooks=extra_hooks,
                lexer=lexer,
                sentinel=sentinel,
            )
            if res is None:
                return None
            if res[0] == "extra":
                _, ha2, ls2, stack_eff2 = res
                push2 = (stack_eff2 >> 8) & 255
                bits2 = (stack_eff2 >> 16) & 0xFFFF
                d2 = push2 - sentinel
                if pop_frames > 255 or d2 > 8:
                    raise _Dynamic
                eff_raw = pop_frames | (d2 << 8) | (bits2 << 16)
                eff_i32 = eff_raw if eff_raw < 2**31 else eff_raw - 2**32
                return (extra_targets[ha2][ls2], -1, eff_i32)
            _, cur, g, (_, st_b) = res
            if st_b != 0:
                raise _Dynamic
            sh = 2 * pop_total
            gm0, gm1, ga0 = g
            if (
                (gm0 << sh) >= (1 << 64)
                or (gm1 << sh) >= (1 << 64)
                or (ga0 << sh) >= (1 << 64)
            ):
                raise _Dynamic
            gid = intern_guard((gm0 << sh, gm1 << sh, ga0 << sh))
            if pop_total > 255:
                raise _Dynamic
            return (intern(cur), gid, pop_total)

        for h_idx, ha in enumerate(unique_hook_afters):
            intern(ha)
            ha_patches: dict[int, Any] = {}
            for r_idx, ep_list in extra_base["exit_patches"].items():
                lo = int(extra_base["offsets"][r_idx])
                hi = int(extra_base["offsets"][r_idx + 1])
                base_def = int(extra_base["defaults"][r_idx])
                row_mask_bits = np.unpackbits(
                    extra_base["masks"][extra_base["mask_ids"][r_idx]].view(np.uint8),
                    bitorder="little",
                ).copy()
                rmap: dict[int, tuple[int, int, int]] = {}
                for pos_i in range(lo, hi):
                    t_id = int(extra_base["tokens"][pos_i])
                    tgt_local = int(extra_base["targets"][pos_i])
                    tgt_enc = (
                        -(2 + h_idx * n_extra_states + tgt_local)
                        if tgt_local >= 0
                        else -1
                    )
                    rmap[t_id] = (tgt_enc, -1, int(extra_base["effects"][pos_i]))
                r_guarded: list[tuple[int, int]] = []
                for t_id, pop_frames, rem_bytes in ep_list:
                    resolved = _resolve_exit_suffix(ha, pop_frames, rem_bytes)
                    if resolved is None:
                        row_mask_bits[t_id] = 0
                        if base_def >= 0:
                            rmap[t_id] = (-1, -1, 0)
                        else:
                            rmap.pop(t_id, None)
                    else:
                        tgt_e, gid_e, eff_e = resolved
                        rmap[t_id] = (tgt_e, gid_e, eff_e)
                        if gid_e < 0:
                            row_mask_bits[t_id] = 1
                        else:
                            row_mask_bits[t_id] = 0
                            r_guarded.append((t_id, gid_e))
                stoks = sorted(rmap)
                n_e = len(stoks)
                t_a = np.asarray(stoks, dtype=np.int32)
                g_tgt = np.empty(n_e, dtype=np.int32)
                g_eg = np.empty(n_e, dtype=np.int32)
                g_eff = np.empty(n_e, dtype=np.int32)
                for ii, t_id in enumerate(stoks):
                    g_tgt[ii], g_eg[ii], g_eff[ii] = rmap[t_id]
                packed = np.packbits(row_mask_bits, bitorder="little").tobytes()
                mid = masks.setdefault(packed, len(masks))
                def_enc = (
                    -(2 + h_idx * n_extra_states + base_def) if base_def >= 0 else -1
                )
                ha_patches[r_idx] = (mid, t_a, g_tgt, g_eff, g_eg, def_enc, r_guarded)

            # Build after_zero_row from `ha` with `pop = sentinel` and guards shifted.
            raw_az: dict[int, tuple[int, int, int]] = {}
            _walk_trie_general(
                ha,
                vocab.byte_trie_root,
                row_out=raw_az,
                exclude=exclude,
                overlay_nodes=overlay_nodes,
                dead_leaves=dead_leaves,
                extra_hooks=extra_hooks,
                extra_targets=extra_targets,
                lexer=lexer,
                sentinel=sentinel,
                intern=intern,
                intern_guard=intern_guard,
                intern_effect=intern_effect,
                m0=0,
                m1=0,
                newly_open=frozenset(),
                set_bits=0,
                cleared=0,
                kz=ha.known_zero,
            )
            # Translate each `raw_az` entry by shifting its guard and emitting pop=sentinel.
            rev_guards = {idx: g for g, idx in guard_map.items()}
            rev_effs = {encode_bitmap_effect(idx): eff for eff, idx in effect_map.items()}
            sh = 2 * sentinel
            az_toks = sorted(raw_az)
            az_n = len(az_toks)
            az_t = np.asarray(az_toks, dtype=np.int32)
            az_tgt = np.empty(az_n, dtype=np.int32)
            az_eg = np.empty(az_n, dtype=np.int32)
            az_eff = np.empty(az_n, dtype=np.int32)
            az_guarded: list[tuple[int, int]] = []
            full.fill(0)
            for ii, tok in enumerate(az_toks):
                tgt_e, gid_e, eff_e = raw_az[tok]
                if eff_e != 0:
                    bm_eff = rev_effs.get(eff_e)
                    if bm_eff is None:
                        # Entered another extra container from after_zero_row:
                        # pop=sentinel + push=(sentinel + d2) -> net push=d2.
                        push2 = ((eff_e & 0xFFFFFFFF) >> 8) & 255
                        bits2 = ((eff_e & 0xFFFFFFFF) >> 16) & 0xFFFF
                        d2 = push2 - sentinel
                        if d2 < 0 or d2 > 8:
                            raise _Dynamic
                        ne = (d2 << 8) | (bits2 << 16)
                        eff_final = ne if ne < 2**31 else ne - 2**32
                    else:
                        _, st_b = bm_eff
                        if st_b != 0:
                            raise _Dynamic
                        eff_final = sentinel
                else:
                    eff_final = sentinel
                if gid_e >= 0:
                    gm0, gm1, ga0 = rev_guards[gid_e]
                    if (
                        (gm0 << sh) >= (1 << 64)
                        or (gm1 << sh) >= (1 << 64)
                        or (ga0 << sh) >= (1 << 64)
                    ):
                        raise _Dynamic
                    gid_final = intern_guard((gm0 << sh, gm1 << sh, ga0 << sh))
                else:
                    gid_final = -1
                az_tgt[ii] = tgt_e
                az_eg[ii] = gid_final
                az_eff[ii] = eff_final
                if gid_final < 0:
                    full[tok] = 1
                else:
                    az_guarded.append((tok, gid_final))
            az_mid = masks.setdefault(
                np.packbits(full, bitorder="little").tobytes(), len(masks)
            )
            ha_patches[extra_base["after_zero_row"]] = (
                az_mid,
                az_t,
                az_tgt,
                az_eff,
                az_eg,
                -1,
                az_guarded,
            )
            extra_patched_rows.append(ha_patches)

        while q_pos < len(queue):
            emit_outer_node(queue[q_pos])
            q_pos += 1

    n_outer = len(ids)
    contexts_list: list[np.ndarray] | None = None
    if extra_base is not None:
        contexts_list = [np.zeros(n_outer, dtype=np.int32)]
        base_mask_remap = np.empty(len(extra_base["masks"]), dtype=np.int32)
        for mi in range(len(extra_base["masks"])):
            packed = extra_base["masks"][mi].tobytes()
            base_mask_remap[mi] = masks.setdefault(packed, len(masks))

        eb_offsets = extra_base["offsets"]
        eb_tokens = extra_base["tokens"]
        eb_targets = extra_base["targets"]
        eb_effects = extra_base["effects"]
        eb_defaults = extra_base["defaults"]
        eb_mask_ids = extra_base["mask_ids"]
        eb_contexts = extra_base["contexts"]

        for h_idx, ha_patches in enumerate(extra_patched_rows):
            state_off = n_outer + h_idx * n_extra_states
            contexts_list.append(eb_contexts)
            for r_idx in range(n_extra_states):
                patched = ha_patches.get(r_idx)
                if patched is not None:
                    mid, t_a, g_tgt, g_eff, g_eg, def_enc, r_guarded = patched
                    ids.append(mid)
                    defaults.append(def_enc)
                    if len(t_a):
                        tokens_parts.append(t_a)
                        targets_parts.append(g_tgt)
                        effects_parts.append(g_eff)
                        eg_parts.append(g_eg)
                        edge_count += len(t_a)
                    if r_guarded:
                        rw, rb, rg = _pack_guarded_words(r_guarded)
                        g_words.extend(rw)
                        g_bits.extend(rb)
                        g_guards.extend(rg)
                    g_offsets.append(len(g_words))
                    offsets.append(edge_count)
                else:
                    ids.append(int(base_mask_remap[eb_mask_ids[r_idx]]))
                    d_loc = int(eb_defaults[r_idx])
                    defaults.append(state_off + d_loc if d_loc >= 0 else -1)
                    lo = int(eb_offsets[r_idx])
                    hi = int(eb_offsets[r_idx + 1])
                    if lo < hi:
                        t_slice = eb_tokens[lo:hi]
                        tgt_slice = eb_targets[lo:hi]
                        tgt_mapped = np.where(
                            tgt_slice >= 0, tgt_slice + state_off, -1
                        ).astype(np.int32)
                        tokens_parts.append(t_slice)
                        targets_parts.append(tgt_mapped)
                        effects_parts.append(eb_effects[lo:hi])
                        eg_parts.append(np.full(hi - lo, -1, dtype=np.int32))
                        edge_count += hi - lo
                    g_offsets.append(len(g_words))
                    offsets.append(edge_count)
        if bounded and (edge_count > 2**21 or len(masks) > 768):
            raise _Dynamic

    mask_data = np.frombuffer(b"".join(masks), np.int32).reshape(len(masks), -1).copy()
    ids_a = np.asarray(ids, dtype=np.int32)
    offsets_a = np.asarray(offsets, dtype=np.int32)
    tokens_a = (
        np.concatenate(tokens_parts) if tokens_parts else np.empty(0, dtype=np.int32)
    )
    targets_a = (
        np.concatenate(targets_parts) if targets_parts else np.empty(0, dtype=np.int32)
    )
    effects_a = (
        np.concatenate(effects_parts) if effects_parts else np.empty(0, dtype=np.int32)
    )
    eg_a = np.concatenate(eg_parts) if eg_parts else np.empty(0, dtype=np.int32)
    defaults_a = np.asarray(defaults, dtype=np.int32)

    if extra_base is not None:
        neg_t = targets_a < -1
        if np.any(neg_t):
            targets_a = targets_a.copy()
            targets_a[neg_t] = n_outer + (-targets_a[neg_t] - 2)
        neg_d = defaults_a < -1
        if np.any(neg_d):
            defaults_a = defaults_a.copy()
            defaults_a[neg_d] = n_outer + (-defaults_a[neg_d] - 2)

    contexts_a = (
        np.concatenate(contexts_list) if contexts_list is not None else None
    )
    has_bm = bool(guard_map or effect_map)
    has_eff = has_bm or (extra_base is not None)
    bitmap_ext = (
        _build_bitmap_ext(
            guard_map, effect_map, eg_a, g_offsets, g_words, g_bits, g_guards
        )
        if has_bm
        else None
    )
    return Plan(
        mask_data,
        ids_a,
        offsets_a,
        tokens_a,
        targets_a,
        defaults_a,
        effects_a if has_eff else None,
        contexts_a,
        initial=0,
        bitmap=bitmap_ext,
    )


class _SubRule:
    """Lightweight view over a subset of `_Rule.entries`."""

    __slots__ = ("entries",)

    def __init__(self, entries):
        self.entries = entries


def _rule_structural_key(rule, seen: set[int] | None = None):
    """Canonical hashable structural key for bounded non-recursive JSON rules."""
    if seen is None:
        seen = set()
    check_budget(1 + len(rule.entries))
    rid = id(rule)
    any_kind = _is_any_json(rule)
    if any_kind is not None:
        return ("any_json", any_kind)
    if rid in seen:
        return None
    seen.add(rid)
    parts = []
    for kind, data in rule.entries:
        if kind == "object":
            ck = []
            for i, name in enumerate(data.names):
                if data.possible & (1 << i):
                    child_k = _rule_structural_key(data.children[i], seen)
                    if child_k is None:
                        seen.remove(rid)
                        return None
                    ck.append((name, bool(data.required & (1 << i)), child_k))
                else:
                    ck.append((name, False, None))
            extra_k = None
            if data.extra is not None:
                extra_k = _rule_structural_key(data.extra, seen)
                if extra_k is None:
                    seen.remove(rid)
                    return None
            parts.append(("object", tuple(ck), extra_k))
        elif kind == "array":
            prefix, item, low, high = data
            pk = []
            for p_rule in prefix:
                k_p = _rule_structural_key(p_rule, seen)
                if k_p is None:
                    seen.remove(rid)
                    return None
                pk.append(k_p)
            ik = None
            if item is not None:
                ik = _rule_structural_key(item, seen)
                if ik is None:
                    seen.remove(rid)
                    return None
            parts.append(("array", tuple(pk), ik, low, high))
        else:
            parts.append((kind, data))
    seen.remove(rid)
    return tuple(parts)


class GraphBuilder:
    """Lower bounded JSON schemas (closed/open objects, arrays, unions) to a byte graph."""

    def __init__(
        self,
        scalar,
        *,
        budget: int = 65536,
        next_obj_id: int = 0,
        allow_extra_json: bool = True,
        sentinel: int = 4,
        end_node: _Node | None = None,
    ):
        self.scalar = scalar
        self.remaining = budget
        self.active: set[int] = set()
        self.text_nodes: dict[_Node, tuple[int, dict[int, _Node]]] = {}
        self.overlay_nodes: dict[_Node, tuple[int, dict[int, _Node], frozenset[int]]] = {}
        self.dead_leaves: set[_Node] = set()
        self.extra_hooks: dict[_Node, tuple[frozenset[int], _Node]] = {}
        self.eos_nodes: set[_Node] = set()
        self._end_node = end_node
        self.next_obj_id = next_obj_id
        self.allow_extra_json = allow_extra_json
        self.sentinel = sentinel
        self._lexer = _lexicon()
        self._any_scalar_layout = None

    def reserve(self, cost: int) -> None:
        check_budget()
        self.remaining -= cost
        if self.remaining < 0:
            raise _Dynamic

    def _get_any_scalar(self):
        if self._any_scalar_layout is None:
            sub = _SubRule(
                [
                    ("boolean", None),
                    ("null", None),
                    ("number", None),
                    ("string", None),
                ]
            )
            self._any_scalar_layout = self.scalar(sub)
        return self._any_scalar_layout

    def _bind_scalar_layout(
        self, node: _Node, layout: SingleParameter, tail: _Node
    ) -> None:
        self.reserve(sum(map(len, layout.constants)) + 8 * len(layout.numeric))
        if layout.raw:
            self.reserve(40)
            node.edges[34], _ = _text_state(tail, self.text_nodes)
        else:
            for raw in layout.strings:
                _literal(node.add(b'"'), raw.decode(), self.reserve).add(b'"', tail)
        if tail is self._end_node:
            for value in layout.constants:
                close = node.add(value)
                close.copy_edges_from(tail)
                self.eos_nodes.add(close)
            rows = [node] + [_Node() for _ in layout.numeric[1:]]
            for row, (complete, transitions) in zip(rows, layout.numeric):
                if complete:
                    row.copy_edges_from(tail)
                    self.eos_nodes.add(row)
                for byte, nxt in transitions:
                    row.edges[byte] = rows[nxt]
        else:
            layout.bind_scalars(node, tail)

    def bind(self, node: _Node, rule, tail: _Node, bit_offset: int) -> None:
        rid = id(rule)
        if rid in self.active or len(self.active) >= 6:
            raise _Dynamic
        any_kind = _is_any_json(rule)
        if any_kind is not None:
            if (
                not self.allow_extra_json
                or bit_offset + 2 * (self.sentinel + 4) > 64
            ):
                raise _Dynamic
            if any_kind == "any":
                self._bind_scalar_layout(node, self._get_any_scalar(), tail)
                self.extra_hooks[node] = (frozenset((123, 91)), tail)
            elif any_kind == "object":
                self.extra_hooks[node] = (frozenset((123,)), tail)
            else:
                self.extra_hooks[node] = (frozenset((91,)), tail)
            return

        self.active.add(rid)
        try:
            self.reserve(8)
            obj_entries = []
            arr_entries = []
            scalar_entries = []
            for kind, data in rule.entries:
                if kind == "object":
                    obj_entries.append(data)
                elif kind == "array":
                    arr_entries.append(data)
                else:
                    scalar_entries.append((kind, data))

            if len(obj_entries) == 1:
                self._obj(node, obj_entries[0], tail, bit_offset)
            elif len(obj_entries) > 1:
                self._obj_union(node, obj_entries, tail, bit_offset)

            if len(arr_entries) == 1:
                self._array(node, arr_entries[0], tail, bit_offset)
            elif len(arr_entries) > 1:
                raise _Dynamic

            if scalar_entries:
                layout = self.scalar(_SubRule(scalar_entries))
                if layout is None:
                    raise _Dynamic
                self._bind_scalar_layout(node, layout, tail)
        finally:
            self.active.remove(rid)

    def _obj(self, node: _Node, fields, tail: _Node, bit_offset: int) -> None:
        if fields.extra is not None:
            self._obj_open(node, fields, tail, bit_offset)
            return
        live_indices = [
            i for i in range(len(fields.names)) if fields.possible & (1 << i)
        ]
        k = len(live_indices)
        if k == 0:
            obj_open = _space(node.add(b"{"))
            obj_open.add(b"}", tail)
            return
        if k == 1:
            idx = live_indices[0]
            obj_open = _space(node.add(b"{"))
            if not (fields.required & (1 << idx)):
                obj_open.add(b"}", tail)
            obj_after = _space(_Node())
            obj_after.add(b"}", tail)
            self.reserve(4)
            leaf = _literal(obj_open.add(b'"'), fields.names[idx], self.reserve)
            value = _space(_space(leaf.add(b'"')).add(b":"))
            self.bind(value, fields.children[idx], obj_after, bit_offset)
            return
        if bit_offset + k > 64:
            raise _Dynamic
        slice_mask = ((1 << k) - 1) << bit_offset
        req_mask = sum(
            1 << (bit_offset + local_i)
            for local_i, orig_i in enumerate(live_indices)
            if fields.required & (1 << orig_i)
        )
        spec = _ObjSpec(self.next_obj_id, bit_offset, k, slice_mask, req_mask)
        self.next_obj_id += 1

        obj_open = _space(_Node(known_zero=slice_mask))
        obj_after = _space(_Node())
        node.edges[ord("{")] = obj_open
        node.set_action(ord("{"), ("enter", spec))
        if req_mask == 0:
            obj_open.edges[ord("}")] = tail
            obj_open.set_action(ord("}"), ("close", spec))
        obj_after.edges[ord("}")] = tail
        obj_after.set_action(ord("}"), ("close", spec))

        key_start = _Node(key_wait=(spec, slice_mask))
        obj_open.edges[ord('"')] = key_start
        after_comma = _space(_Node(key_wait=(spec, slice_mask)))
        obj_after.edges[ord(",")] = after_comma
        after_comma.edges[ord('"')] = key_start

        reachable: dict[_Node, int] = {}
        value_cache: dict[tuple, _Node] = {}
        for local_i, orig_i in enumerate(live_indices):
            bit = 1 << (bit_offset + local_i)
            self.reserve(4)
            leaf = _literal_tracked(
                key_start, fields.names[orig_i], bit, reachable, self.reserve
            )
            child_rule = fields.children[orig_i]
            sc = (
                None
                if any(k_e in ("object", "array") for k_e, _ in child_rule.entries)
                else self.scalar(child_rule)
            )
            val_key = ("scalar", sc) if sc is not None else ("rule", id(child_rule))
            colon = value_cache.get(val_key)
            if colon is None:
                colon = _space(_Node())
                val_entry = _space(_Node())
                colon.edges[ord(":")] = val_entry
                self.bind(val_entry, child_rule, obj_after, bit_offset + k)
                value_cache[val_key] = colon
            if ord('"') in leaf.edges:
                raise ValueError("duplicate or ambiguous property name")
            leaf.edges[ord('"')] = colon
            leaf.set_action(ord('"'), ("key_end", spec, bit))

        for trie_node, mask in reachable.items():
            trie_node.key_wait = (spec, mask)
            if mask.bit_count() == 1:
                trie_node.known_zero = mask

    def _obj_open(self, node: _Node, fields, tail: _Node, bit_offset: int) -> None:
        live_indices = [
            i for i in range(len(fields.names)) if fields.possible & (1 << i)
        ]
        dead_indices = [
            i for i in range(len(fields.names)) if not (fields.possible & (1 << i))
        ]
        k = len(live_indices)
        if bit_offset + k > 64:
            raise _Dynamic

        if not fields.names:
            if _is_any_json(fields.extra) == "any":
                if (
                    not self.allow_extra_json
                    or bit_offset + 2 * (self.sentinel + 4) > 64
                ):
                    raise _Dynamic
                self.extra_hooks[node] = (frozenset((123,)), tail)
                return
            obj_open = _space(node.add(b"{"))
            obj_open.add(b"}", tail)
            obj_after = _space(_Node())
            obj_after.add(b"}", tail)
            after_comma = _space(obj_after.add(b","))
            extra_colon = _space(_Node())
            extra_val = _space(extra_colon.add(b":"))
            key_text, _ = _text_state(extra_colon, self.text_nodes)
            obj_open.edges[ord('"')] = key_text
            after_comma.edges[ord('"')] = key_text
            self.bind(extra_val, fields.extra, obj_after, bit_offset)
            return

        spec = None
        slice_mask = ((1 << k) - 1) << bit_offset if k else 0
        req_mask = sum(
            1 << (bit_offset + local_i)
            for local_i, orig_i in enumerate(live_indices)
            if fields.required & (1 << orig_i)
        )
        if k > 0:
            spec = _ObjSpec(self.next_obj_id, bit_offset, k, slice_mask, req_mask)
            self.next_obj_id += 1

        obj_open = _space(_Node(known_zero=slice_mask))
        obj_after = _space(_Node())
        node.edges[ord("{")] = obj_open
        if spec is not None:
            node.set_action(ord("{"), ("enter", spec))
        if req_mask == 0:
            obj_open.edges[ord("}")] = tail
            if spec is not None:
                obj_open.set_action(ord("}"), ("close", spec))
        obj_after.edges[ord("}")] = tail
        if spec is not None:
            obj_after.set_action(ord("}"), ("close", spec))

        text_lex = self._lexer[_VALUE][34]
        key_start = _Node()
        lex_map: dict[_Node, int] = {key_start: text_lex}
        obj_open.edges[ord('"')] = key_start
        after_comma = _space(obj_after.add(b","))
        after_comma.edges[ord('"')] = key_start

        # Wire obj_after's `,` and `}` BEFORE binding values so scalar numbers copy them!
        extra_colon = _space(_Node())
        extra_val = _space(extra_colon.add(b":"))
        self.bind(extra_val, fields.extra, obj_after, bit_offset + k)
        _, extra_group = _text_state(extra_colon, self.text_nodes)

        leaf_nodes: set[_Node] = set()
        value_cache: dict[tuple, _Node] = {}
        for local_i, orig_i in enumerate(live_indices):
            bit = 1 << (bit_offset + local_i)
            self.reserve(4)
            leaf = _literal_tracked_lex(
                key_start, fields.names[orig_i], lex_map, self._lexer, self.reserve
            )
            child_rule = fields.children[orig_i]
            sc = (
                None
                if any(k_e in ("object", "array") for k_e, _ in child_rule.entries)
                else self.scalar(child_rule)
            )
            val_key = ("scalar", sc) if sc is not None else ("rule", id(child_rule))
            colon = value_cache.get(val_key)
            if colon is None:
                colon = _space(_Node())
                val_entry = _space(_Node())
                colon.edges[ord(":")] = val_entry
                self.bind(val_entry, child_rule, obj_after, bit_offset + k)
                value_cache[val_key] = colon
            if ord('"') in leaf.edges or leaf in leaf_nodes:
                raise ValueError("duplicate or ambiguous property name")
            leaf.edges[ord('"')] = colon
            leaf.set_action(ord('"'), ("key_end", spec, bit))
            leaf_nodes.add(leaf)

        for orig_i in dead_indices:
            self.reserve(4)
            leaf = _literal_tracked_lex(
                key_start, fields.names[orig_i], lex_map, self._lexer, self.reserve
            )
            self.dead_leaves.add(leaf)
            leaf_nodes.add(leaf)

        for trie_node, lex_s in lex_map.items():
            ob = set(trie_node.edges.keys())
            if trie_node in leaf_nodes:
                ob.add(34)
            self.overlay_nodes[trie_node] = (lex_s, extra_group, frozenset(ob))

    def _obj_union(
        self, node: _Node, obj_entries: list, tail: _Node, bit_offset: int
    ) -> None:
        m = len(obj_entries)
        if m > 8 or any(f.extra is not None for f in obj_entries):
            raise _Dynamic
        all_names = sorted(
            {
                name
                for f in obj_entries
                for i, name in enumerate(f.names)
                if f.possible & (1 << i)
            }
        )
        k = len(all_names)
        if k == 0:
            obj_open = _space(node.add(b"{"))
            obj_open.add(b"}", tail)
            return
        if bit_offset + k > 64:
            raise _Dynamic
        name_to_local = {name: i for i, name in enumerate(all_names)}
        slice_mask = ((1 << k) - 1) << bit_offset
        obj_id = self.next_obj_id
        self.next_obj_id += 1
        enter_spec = _ObjSpec(obj_id, bit_offset, k, slice_mask, 0)

        spec_cache: dict[int, _ObjSpec] = {0: enter_spec}

        def spec_for_req(req: int) -> _ObjSpec:
            sp = spec_cache.get(req)
            if sp is None:
                sp = _ObjSpec(obj_id, bit_offset, k, slice_mask, req)
                spec_cache[req] = sp
            return sp

        branch_possible = [0] * m
        branch_required = [0] * m
        branch_child: list[dict[str, Any]] = [{} for _ in range(m)]
        for b, f in enumerate(obj_entries):
            for i, name in enumerate(f.names):
                if f.possible & (1 << i):
                    bit = 1 << (bit_offset + name_to_local[name])
                    branch_possible[b] |= bit
                    if f.required & (1 << i):
                        branch_required[b] |= bit
                    branch_child[b][name] = f.children[i]

        # Pass 1: Analyze value transitions across reachable alive_mask subsets
        # BEFORE creating byte nodes so every `obj_after[mask]` has its complete
        # `,` and `}` edges wired before any scalar/number copies them.
        all_mask = (1 << m) - 1
        seen_masks = {all_mask}
        bfs = [all_mask]
        transitions: list[tuple[int, int, int]] = []
        plan_by_mask_prop: dict[tuple[int, str], tuple] = {}

        def enqueue_mask(dst: int) -> None:
            if dst not in seen_masks:
                if len(seen_masks) >= 32:
                    raise _Dynamic
                seen_masks.add(dst)
                bfs.append(dst)

        for alive_mask in bfs:
            for local_i, prop_name in enumerate(all_names):
                branches_with_p = [
                    b
                    for b in range(m)
                    if (alive_mask & (1 << b)) and prop_name in branch_child[b]
                ]
                if not branches_with_p:
                    continue
                key_bit = 1 << (bit_offset + local_i)
                if len(branches_with_p) == 1:
                    dst_m = 1 << branches_with_p[0]
                    enqueue_mask(dst_m)
                    transitions.append((alive_mask, key_bit, dst_m))
                    plan_by_mask_prop[(alive_mask, prop_name)] = (
                        "single",
                        branch_child[branches_with_p[0]][prop_name],
                        dst_m,
                    )
                    continue

                keys_by_b = [
                    _rule_structural_key(branch_child[b][prop_name])
                    for b in branches_with_p
                ]
                if all(rk is not None and rk == keys_by_b[0] for rk in keys_by_b):
                    dst_m = sum(1 << b for b in branches_with_p)
                    enqueue_mask(dst_m)
                    transitions.append((alive_mask, key_bit, dst_m))
                    plan_by_mask_prop[(alive_mask, prop_name)] = (
                        "single",
                        branch_child[branches_with_p[0]][prop_name],
                        dst_m,
                    )
                    continue

                str_raw_mask = 0
                str_const_masks: dict[bytes, int] = {}
                bool_null_masks: dict[bytes, int] = {}
                num_table_by_b: list[tuple[int, Any]] = []
                num_const_masks: dict[bytes, int] = {}
                obj_by_key: dict[Any, tuple[int, Any]] = {}
                arr_by_key: dict[Any, tuple[int, Any]] = {}

                for b in branches_with_p:
                    bbit = 1 << b
                    r = branch_child[b][prop_name]
                    sc_entries = []
                    for ek, ed in r.entries:
                        if ek == "object":
                            rk = _rule_structural_key(_SubRule([(ek, ed)]))
                            if rk is None:
                                raise _Dynamic
                            prev_m, prev_r = obj_by_key.get(
                                rk, (0, _SubRule([(ek, ed)]))
                            )
                            obj_by_key[rk] = (prev_m | bbit, prev_r)
                        elif ek == "array":
                            rk = _rule_structural_key(_SubRule([(ek, ed)]))
                            if rk is None:
                                raise _Dynamic
                            prev_m, prev_r = arr_by_key.get(
                                rk, (0, _SubRule([(ek, ed)]))
                            )
                            arr_by_key[rk] = (prev_m | bbit, prev_r)
                        else:
                            sc_entries.append((ek, ed))
                    if sc_entries:
                        sc = self.scalar(_SubRule(sc_entries))
                        if sc is None:
                            raise _Dynamic
                        if sc.raw:
                            str_raw_mask |= bbit
                        else:
                            for s in sc.strings:
                                str_const_masks[s] = str_const_masks.get(s, 0) | bbit
                        for c in sc.constants:
                            if c in (b"true", b"false", b"null"):
                                bool_null_masks[c] = bool_null_masks.get(c, 0) | bbit
                            else:
                                num_const_masks[c] = num_const_masks.get(c, 0) | bbit
                        if sc.numeric:
                            num_table_by_b.append((bbit, sc.numeric))

                if len(obj_by_key) > 1 or len(arr_by_key) > 1:
                    raise _Dynamic
                if str_raw_mask and str_const_masks:
                    raise _Dynamic
                if num_table_by_b and (
                    num_const_masks
                    or any(nt != num_table_by_b[0][1] for _, nt in num_table_by_b)
                ):
                    raise _Dynamic

                dsts: set[int] = set()
                if obj_by_key:
                    dsts.add(next(iter(obj_by_key.values()))[0])
                if arr_by_key:
                    dsts.add(next(iter(arr_by_key.values()))[0])
                if str_raw_mask:
                    dsts.add(str_raw_mask)
                dsts.update(str_const_masks.values())
                dsts.update(bool_null_masks.values())
                if num_table_by_b:
                    dsts.add(sum(bb for bb, _ in num_table_by_b))
                dsts.update(num_const_masks.values())
                for dst_m in dsts:
                    enqueue_mask(dst_m)
                    transitions.append((alive_mask, key_bit, dst_m))
                plan_by_mask_prop[(alive_mask, prop_name)] = (
                    "split",
                    obj_by_key,
                    arr_by_key,
                    str_raw_mask,
                    str_const_masks,
                    bool_null_masks,
                    num_table_by_b,
                    num_const_masks,
                )

        # Compute exact keys possibly seen at every reachable alive_mask.
        maybe_seen: dict[int, int] = {mask: 0 for mask in seen_masks}
        changed = True
        while changed:
            changed = False
            for src_m, key_bit, dst_m in transitions:
                new_val = maybe_seen[dst_m] | maybe_seen[src_m] | key_bit
                if new_val != maybe_seen[dst_m]:
                    maybe_seen[dst_m] = new_val
                    changed = True

        # Validate closable required masks before constructing any nodes.
        close_req_by_mask: dict[int, int | None] = {}
        for alive_mask in seen_masks:
            closable_reqs = {
                branch_required[b]
                for b in range(m)
                if (alive_mask & (1 << b))
                and (branch_required[b] & ~maybe_seen[alive_mask]) == 0
            }
            if len(closable_reqs) > 1:
                raise _Dynamic
            close_req_by_mask[alive_mask] = (
                next(iter(closable_reqs)) if closable_reqs else None
            )

        # Pass 2: Allocate all obj_after[mask] and key_start[mask] with `,` and `}`
        # already wired, then populate tries and bind all values.
        obj_open = _space(_Node(known_zero=slice_mask))
        node.edges[ord("{")] = obj_open
        node.set_action(ord("{"), ("enter", enter_spec))
        if any(branch_required[b] == 0 for b in range(m)):
            obj_open.edges[ord("}")] = tail
            obj_open.set_action(ord("}"), ("close", enter_spec))

        obj_after_by_mask: dict[int, _Node] = {}
        key_start_by_mask: dict[int, _Node] = {}
        for alive_mask in seen_masks:
            union_keys_mask = 0
            for b in range(m):
                if alive_mask & (1 << b):
                    union_keys_mask |= branch_possible[b]
            aft = _space(_Node())
            req = close_req_by_mask[alive_mask]
            if req is not None:
                aft.edges[ord("}")] = tail
                aft.set_action(ord("}"), ("close", spec_for_req(req)))
            ks = _Node(key_wait=(enter_spec, union_keys_mask))
            after_comma = _space(_Node(key_wait=(enter_spec, union_keys_mask)))
            aft.edges[ord(",")] = after_comma
            after_comma.edges[ord('"')] = ks
            obj_after_by_mask[alive_mask] = aft
            key_start_by_mask[alive_mask] = ks
        obj_open.edges[ord('"')] = key_start_by_mask[all_mask]

        for alive_mask in bfs:
            ks = key_start_by_mask[alive_mask]
            reachable: dict[_Node, int] = {}
            for local_i, prop_name in enumerate(all_names):
                spec_entry = plan_by_mask_prop.get((alive_mask, prop_name))
                if spec_entry is None:
                    continue
                bit = 1 << (bit_offset + local_i)
                self.reserve(4)
                leaf = _literal_tracked(ks, prop_name, bit, reachable, self.reserve)
                colon = _space(_Node())
                val_entry = _space(_Node())
                colon.edges[ord(":")] = val_entry
                if spec_entry[0] == "single":
                    _, child_r, dst_m = spec_entry
                    self.bind(
                        val_entry, child_r, obj_after_by_mask[dst_m], bit_offset + k
                    )
                else:
                    (
                        _,
                        obj_by_key,
                        arr_by_key,
                        str_raw_mask,
                        str_const_masks,
                        bool_null_masks,
                        num_table_by_b,
                        num_const_masks,
                    ) = spec_entry
                    if obj_by_key:
                        dst_m, sub_r = next(iter(obj_by_key.values()))
                        self.bind(
                            val_entry,
                            sub_r,
                            obj_after_by_mask[dst_m],
                            bit_offset + k,
                        )
                    if arr_by_key:
                        dst_m, sub_r = next(iter(arr_by_key.values()))
                        self.bind(
                            val_entry,
                            sub_r,
                            obj_after_by_mask[dst_m],
                            bit_offset + k,
                        )
                    if str_raw_mask:
                        self.reserve(40)
                        val_entry.edges[34], _ = _text_state(
                            obj_after_by_mask[str_raw_mask], self.text_nodes
                        )
                    elif str_const_masks:
                        quote = val_entry.add(b'"')
                        for s_bytes, dst_m in sorted(str_const_masks.items()):
                            leaf_s = _literal(quote, s_bytes.decode(), self.reserve)
                            leaf_s.add(b'"', obj_after_by_mask[dst_m])
                    for lit, dst_m in sorted(bool_null_masks.items()):
                        val_entry.add(lit, obj_after_by_mask[dst_m])
                    if num_table_by_b:
                        dst_m = sum(bb for bb, _ in num_table_by_b)
                        sc_num = SingleParameter(numeric=num_table_by_b[0][1])
                        self.reserve(8 * len(sc_num.numeric))
                        sc_num.bind_scalars(val_entry, obj_after_by_mask[dst_m])
                    elif num_const_masks:
                        for lit, dst_m in sorted(num_const_masks.items()):
                            close = val_entry.add(lit)
                            dst_node = obj_after_by_mask[dst_m]
                            for b_ws, t_ws in dst_node.edges.items():
                                if b_ws in close.edges and close.edges[b_ws] is not t_ws:
                                    raise _Dynamic
                            close.copy_edges_from(dst_node)
                if ord('"') in leaf.edges:
                    raise ValueError("duplicate or ambiguous property name")
                leaf.edges[ord('"')] = colon
                leaf.set_action(ord('"'), ("key_end", enter_spec, bit))

            for trie_node, mask in reachable.items():
                trie_node.key_wait = (enter_spec, mask)
                if mask.bit_count() == 1:
                    trie_node.known_zero = mask

    def _array(self, node: _Node, data, tail: _Node, bit_offset: int) -> None:
        prefix, item, low, high = data
        if not prefix and low == 0 and high is None and _is_any_json(item) == "any":
            if (
                not self.allow_extra_json
                or bit_offset + 2 * (self.sentinel + 4) > 64
            ):
                raise _Dynamic
            self.extra_hooks[node] = (frozenset((91,)), tail)
            return

        if high is not None:
            limit = high
        elif item is None:
            limit = len(prefix)
        else:
            limit = max(len(prefix), low, 1)
        if limit > 16:
            raise _Dynamic
        self.reserve(4 * (limit + 1))

        after = [_space(node.add(b"["))] + [_space(_Node()) for _ in range(limit)]
        val_entries: list[_Node | None] = [None] * (limit + 1)
        # Wire `]` and `,` on ALL `after[c]` FIRST so scalar/number values bound
        # below copy the complete outgoing edge set of `after[nxt]`.
        for c in range(limit + 1):
            if c >= low:
                after[c].add(b"]", tail)
            can_next = (c < high if high is not None else True) and (
                c < len(prefix) or item is not None
            )
            if can_next:
                if c == 0:
                    val_entries[0] = _space(_Node())
                else:
                    val_entries[c] = _space(after[c].add(b","))

        for c in range(limit + 1):
            val = val_entries[c]
            if val is None:
                continue
            child = prefix[c] if c < len(prefix) else item
            nxt = c + 1 if high is not None else min(c + 1, limit)
            self.bind(val, child, after[nxt], bit_offset)
            if c == 0:
                after[0].copy_edges_from(val, skip=_WS)
                if val in self.extra_hooks:
                    self.extra_hooks[after[0]] = self.extra_hooks.pop(val)


def compile_closed(vocab: Vocab, rule, scalar) -> Plan | None:
    """Lower bounded JSON schemas (closed/open objects, arrays, unions) to a GPU Plan.

    Nested objects allocate disjoint bit slices within the 64-bit stack word
    (up to 64 total fields along any root-to-leaf path). Open objects with
    unrestricted arbitrary JSON values attach a cached 2-bit depth-stack
    subgraph above a zero-sentinel guard so the seen-field bitmap is preserved
    across arbitrary nesting.
    """
    entry = _space(_Node())
    end = _space(_Node())
    builder = GraphBuilder(scalar, budget=65536, allow_extra_json=True, end_node=end)
    try:
        builder.bind(entry, rule, end, 0)
        return _compile_bitmap(
            vocab,
            entry,
            end,
            text_nodes=builder.text_nodes,
            overlay_nodes=builder.overlay_nodes,
            dead_leaves=builder.dead_leaves,
            extra_hooks=builder.extra_hooks,
            eos_nodes=builder.eos_nodes,
            response=True,
            bounded=True,
        )
    except _Dynamic:
        return None
