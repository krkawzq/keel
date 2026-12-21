# SPDX-License-Identifier: Apache-2.0
"""DEEPSEEK_V41 tool and response schemas. Immutable rules, per-generation cursors."""

from __future__ import annotations

import ctypes
import hashlib
import json
import struct
import threading
import weakref
from functools import lru_cache

import numpy as np

from vllm.keel.runtime.compile_budget import CompileLimit, check_budget, check_schema
from vllm.keel.runtime.grammar import GrammarBackend
from vllm.keel.runtime.grammar_codec import register_host
from vllm.keel.runtime.schema_plan import (
    _HEX,
    _SPACE,
    _WS,
    _depth,
    _digit,
    _Fields,
    _live,
    _minimum_depth,
    _number_complete,
    _Rule,
)
from vllm.keel.runtime.schema_plan import (
    _Compiler as _Compiler,
)

from .constraint_plan import Plan, Vocab
from .schema_codec import export_schema, import_schema
from .schema_tools import (
    END_GROUP,
    END_INVOKE,
    END_PARAM,
    JSON,
    MARK,
    MARK_TEXT,
    NAME_BAD,
    OPEN,
    PARAM,
    RAW,
    _pieces,
    utf8,
)
from .schema_tools import (
    _tool_fields as _tool_fields,
)
from .tool_compiler import (
    TOOL_TIMEOUT,
    close_compiler,
    compile_declaration,
    warm_compiler,
)


def _value(rule, dsml, path):
    for kind, data in rule.at(path):
        if kind == "quoted":
            if dsml:
                yield (JSON[1:], _WS, b'"', ("string",), _WS, END_PARAM + b"\n")
            continue
        string = kind == "string"
        if isinstance(data, tuple) and data[0] == "constant":
            value = data[1]
            if string and not dsml:
                paths = [(b'"', ("literal", value, 0))]
            else:
                literal = value if string else json.dumps(value, allow_nan=False)
                paths = [(literal.encode(),)] if literal else [()]
        elif string:
            paths = [(("raw", 0),)] if dsml else [(b'"', ("string",))]
        elif kind == "object":
            paths = [(b"{", _WS, ("fields", data, 0, False, True))]
        elif kind == "array":
            paths = [(b"[", _WS, ("array", data, 0))]
        elif kind == "null":
            paths = [(b"null",)]
        elif kind == "boolean":
            paths = [(b"true",), (b"false",)]
        else:
            paths = [(("num", kind == "integer", data, "start", b""),)]
        for path in paths:
            if not dsml:
                yield path
            elif not string:
                yield (JSON[1:], _WS) + path + (_WS, END_PARAM + b"\n")
            elif path and not isinstance(path[0], bytes):
                # The raw scanner owns the entire closing delimiter.
                yield (RAW[1:], *path, b"\n")
            else:
                yield (RAW[1:], *path, END_PARAM + b"\n")


def _branches(op, path):
    tag = op[0]
    if tag == "value":
        yield from _value(*op[1:], path)
    elif tag == "fields":
        _, fields, seen, dsml, first = op
        if not fields.required & ~seen:
            yield () if dsml else (b"}",)
        if fields.extra or fields.possible & ~seen:
            head = (PARAM,) if dsml else ((b'"',) if first else (b",", _WS, b'"'))
            yield (*head, ("key", fields, seen, dsml, fields.root, False))
    elif tag == "array":
        _, data, count = op
        prefix, item, low, high = data
        if count >= low:
            yield (b"]",)
        if high is None or count < high:
            child = prefix[count] if count < len(prefix) else item
            # Once the prefix and lower bound are satisfied, an unbounded
            # homogeneous array reuses a single continuation.
            nxt = (
                count + 1
                if high is not None
                else min(count + 1, max(len(prefix), low, 1))
            )
            head = (b",", _WS) if count else ()
            yield (*head, ("value", child, False), _WS, ("array", data, nxt))
    elif tag == "calls":
        _, index, parallel = op
        yield (
            OPEN,
            ("dispatch", index, index.root),
            END_INVOKE,
            ("end", op if parallel else None),
        )
    elif tag == "body":
        for fields in op[1]:
            yield (("fields", fields, 0, True, True),)
    elif tag == "end":
        yield (END_GROUP,)
        if op[1] is not None:
            yield (op[1],)


def _expand(paths):
    todo = list(paths)
    done = set()
    while todo:
        check_budget()
        path = todo.pop()
        if not path or isinstance(path[0], bytes):
            done.add(path)
            continue
        head = path[0]
        kind = head[0]
        if kind in {"fields", "array", "value", "calls", "body", "end"}:
            todo.extend(p + path[1:] for p in _branches(head, path))
        else:
            if kind in {"ws", "newline"} or (kind == "num" and _number_complete(head)):
                todo.append(path[1:])
            done.add(path)
    return frozenset(done)


def _char(head, char):
    if head[0] == "literal":
        _, value, pos = head
        return (
            ("literal", value, pos + len(char)) if value.startswith(char, pos) else None
        )
    if head[0] == "string":
        return head
    _, fields, seen, dsml, cursor, _ = head
    for c in char:
        if cursor is None:
            break
        cursor = fields.edges(cursor).get(c)
    if fields.extra is None and not _live(cursor, fields.possible & ~seen):
        return None
    return ("key", fields, seen, dsml, cursor, True)


def _remaining(head):
    if head[0] == "literal":
        return head[1][head[2] : head[2] + 1]
    _, fields, seen, _, cursor, _ = head
    bits = fields.possible & ~seen
    return (c for c, span in fields.edges(cursor).items() if _live(span, bits))


def _key_prefix(head, pending):
    return (
        head[0] != "literal" and (head[0] != "key" or head[1].extra is not None)
    ) or any(s.encode().startswith(pending) for s in _remaining(head))


def _escape_prefix(head, digits, high):
    if head[0] != "literal" and (head[0] != "key" or head[1].extra is not None):
        return True
    for name in _remaining(head):
        n = ord(name[0])
        if high:
            if n < 65536 or 0xD800 + ((n - 65536) >> 10) != high:
                continue
            n = 0xDC00 + ((n - 65536) & 1023)
        elif n >= 65536:
            n = 0xD800 + ((n - 65536) >> 10)
        if f"{n:04x}".encode().startswith(digits.lower()):
            return True
    return False


def _key_end(head):
    _, fields, seen, dsml, cursor, nonempty = head
    if dsml and not nonempty:
        return None
    if cursor is not None and len(fields.names[cursor[0]]) == cursor[2]:
        index = cursor[0]
        if not (fields.possible & ~seen & (1 << index)):
            return None
        seen |= 1 << index
        child = fields.children[index]
    else:
        child = fields.extra
    if child is None:
        return None
    return (
        *(() if dsml else (_WS, b":", _WS)),
        ("value", child, dsml),
        *(() if dsml else (_WS,)),
        ("fields", fields, seen, dsml, False),
    )


_ESC = {ord(k): v for k, v in zip('"\\/bfnrt', '"\\/\b\f\n\r\t', strict=True)}


def _escape(head, x):
    _, dest, digits, high = head
    if digits is None:
        if x in _ESC:
            nxt = _char(dest, _ESC[x])
            return (nxt,) if nxt else None
        return (("escape", dest, b"", 0),) if x == 117 else None
    if x not in _HEX:
        return None
    digits = digits + bytes([x])
    if not _escape_prefix(dest, digits, high):
        return None
    if high and digits[0] not in b"dD":
        return None
    if len(digits) == 2:
        upper = int(digits, 16)
        if high and not 0xDC <= upper <= 0xDF or not high and 0xDC <= upper <= 0xDF:
            return None
    if len(digits) < 4:
        return (("escape", dest, digits, high),)
    n = int(digits, 16)
    if high:
        n = 0x10000 + ((high - 0xD800) << 10) + n - 0xDC00
    elif 0xD800 <= n <= 0xDBFF:
        return (b"\\u", ("escape", dest, b"", n))
    nxt = _char(dest, chr(n))
    return (nxt,) if nxt else None


def _advance(head, x):
    if isinstance(head, bytes):
        if head[0] != x:
            return None
        return (head[1:],) if len(head) > 1 else ()
    tag = head[0]
    if tag == "dispatch":
        _, index, cursor = head
        target = index.edges(cursor).get(x)
        if target is None:
            return None
        if len(index.names[target[0]]) == target[2]:
            return (("newline",), ("body", index.children[target[0]]))
        return (("dispatch", index, target),)
    if tag == "ws":
        return (head,) if x in _SPACE else None
    if tag == "newline":
        return () if x == 10 else None
    if tag == "num":
        nxt = _digit(head, x)
        return (nxt,) if nxt else None
    if tag == "escape":
        return _escape(head, x)
    if tag == "cont":
        _, n, low, high, pending, dest = head
        if not low <= x <= high:
            return None
        pending += bytes([x])
        if n > 1:
            if not _key_prefix(dest, pending):
                return None
            return (("cont", n - 1, 128, 191, pending, dest),)
        nxt = dest if dest[0] == "raw" else _char(dest, pending.decode())
        return (nxt,) if nxt else None
    if tag == "raw":
        k = head[1]
        if x == END_PARAM[k]:
            return (("raw", k + 1),) if k + 1 < len(END_PARAM) else ()
        if x == 255 or x < 128:
            return (("raw", int(x == 60)),)
        head = ("raw", 0)
    else:
        dsml = tag == "key" and head[3]
        if x == 34:
            if tag == "literal":
                return () if head[2] == len(head[1]) else None
            return () if tag == "string" else _key_end(head)
        if dsml and (x in NAME_BAD or x == 255):
            return None
        if not dsml:
            if x < 32:
                return None
            if x == 92:
                if not _escape_prefix(head, b"", 0):
                    return None
                return (("escape", head, None, 0),)
            if x == 255:
                nxt = _char(head, MARK_TEXT)
                return (nxt,) if nxt else None
        if x < 128:
            nxt = _char(head, chr(x))
            return (nxt,) if nxt else None
    if (d := utf8(x)) and _key_prefix(head, bytes([x])):
        return (("cont", *d, bytes([x]), head),)
    return None


def _consume(state, piece):
    for x in piece:
        state = _expand(
            nxt + path[1:]
            for path in state
            if path and (nxt := _advance(path[0], x)) is not None
        )
        if not state:
            break
    return state


class _Index:
    """Classify grammar-independent pieces once per tokenizer."""

    def __init__(self, vocab):
        # Partial scalars are valid prefixes but never accept a delimiter.
        groups, _, _, _, raw_edges, _ = _pieces(vocab)
        size = ((vocab.vocab_size + 31) // 32) * 32
        self.groups = groups
        self.raw = np.zeros(size, np.uint8)
        self.name = np.zeros_like(self.raw)
        self.string = np.zeros_like(self.raw)
        complete = np.zeros_like(self.raw)
        self.name_ends = []
        self.string_ends = []
        self.whitespace = np.zeros_like(self.raw)
        self.after_space = []
        self.string_tails = {}
        self.text = np.zeros_like(self.raw)
        self.numbers = {}
        queue = [vocab.byte_trie_root]
        for node in queue:
            for x in _SPACE:
                child = node.children.get(x)
                if child is not None:
                    queue.append(child)
                    if any(c not in _SPACE for c in child.children):
                        self.after_space.append(child)
        for bucket in groups.values():
            for t, piece in bucket:
                if t == vocab.dsml_id:
                    continue
                try:
                    piece.decode()
                    complete[t] = 1
                except UnicodeDecodeError as e:
                    if e.reason != "unexpected end of data":
                        continue
                self.raw[t] = 1
                if piece[0] in _SPACE:
                    tail = piece.lstrip(_SPACE)
                    if not tail:
                        self.whitespace[t] = 1
                quote = piece.find(b'"')
                if quote >= 0:
                    if not any(c in piece[:quote] for c in NAME_BAD):
                        self.name_ends.append((t, piece))
                elif not any(c in piece for c in NAME_BAD):
                    self.name[t] = 1
                if quote >= 0 or b"\\" in piece:
                    self.string_ends.append((t, piece))
                    self.classify_string(t, piece)
                elif min(piece) >= 32:
                    self.string[t] = 1
        # Only complete UTF-8 pieces can return to the same lexical
        # state. A raw suffix '<' or '</' may start a native terminator.
        for t in (vocab.think_start_id, vocab.think_end_id, vocab.dsml_id):
            if 0 <= t < vocab.vocab_size:
                complete[t] = 0
        string_loop = np.packbits(self.string & complete, bitorder="little").tobytes()
        for token, piece in raw_edges:
            if piece.endswith((b"<", b"</")):
                complete[token] = 0
        self.loops = {
            ("string",): string_loop,
            ("raw", 0): np.packbits(self.raw & complete, bitorder="little").tobytes(),
        }
        self.text |= self.string
        self.banned = np.array(list(vocab.default_banned_ids), np.int32)
        self.close = {}
        for pos in range(3, len(END_PARAM)):
            suffix = END_PARAM[pos:]
            self.close[pos] = [
                (token, piece)
                for token, piece in groups.get(suffix[0], ())
                if piece.startswith(suffix)
            ]
        for integer in (True, False):
            phases = ("start", "negative", "zero", "digit")
            if not integer:
                phases += ("point", "fraction", "exp", "sign", "power")
            for phase in phases:
                self.number(("num", integer, None, phase, b""))

    def classify_string(self, token, piece):
        # Closing the string can cross into its enclosing container.
        # Only those trailing bytes depend on the current stack.
        path = (("string",),)
        for i, x in enumerate(piece):
            nxt = _advance(path[0], x)
            if nxt is None:
                return
            path = nxt + path[1:]
            if not path:
                tail = piece[i + 1 :]
                if tail:
                    self.string_tails.setdefault(tail[0], []).append((token, tail))
                    return
                break
        self.text[token] = 1

    def number(self, head):
        if head in self.numbers:
            return self.numbers[head]
        bits = np.zeros_like(self.raw)
        edges = []
        for byte in _first(head, self.groups):
            for token, piece in self.groups.get(byte, ()):
                op = head
                for char in piece:
                    nxt = _digit(op, char)
                    if nxt is None:
                        if char in b" \t\r\n,]}<" and _number_complete(op):
                            edges.append((token, piece))
                        break
                    op = nxt
                else:
                    bits[token] = 1
        self.numbers[head] = bits, edges
        return bits, edges


_index = lru_cache(maxsize=2)(_Index)


def _json_end_pieces(index, head):
    if head[0] == "key" and head[3]:
        return index.name, index.name_ends
    return index.string, index.string_ends


def _first(head, children):
    if isinstance(head, bytes):
        return head[:1]
    tag = head[0]
    if tag == "dispatch":
        return head[1].edges(head[2]).keys()
    if tag == "ws":
        return _SPACE
    if tag == "newline":
        return b"\n"
    if tag == "num":
        return [c for c in b"0123456789+-.eE" if _digit(head, c)]
    if tag == "escape":
        return b'"\\/bfnrtu' if head[2] is None else _HEX
    if tag == "literal" or tag == "key" and head[1].extra is None:
        return {34, 92, *(s.encode()[0] for s in _remaining(head))}
    return children.keys()


def _walk(node, path, valid):
    check_budget()
    if not path:
        return
    head = path[0]
    for x in _first(head, node.children):
        child = node.children.get(x)
        if x == 255 or child is None:
            continue
        nxt = _advance(head, x)
        if nxt is not None:
            for token in child.token_ids:
                valid[token] = 1
            if child.children:
                for tail in _expand((nxt + path[1:],)):
                    _walk(child, tail, valid)


def _row(vocab, state, reserved):
    index = _index(vocab)
    valid = np.zeros_like(index.raw)
    for path in state:
        if not path:
            valid[vocab.eos_id] = 1
            continue
        head = path[0]
        if head[0] == "ws":
            valid |= index.whitespace
            tails = _expand((path[1:],))
            for tail in tails:
                if tail and tail[0] != _WS:
                    for node in index.after_space:
                        _walk(node, tail, valid)
            continue
        if head[0] == "raw":
            if head[1] < 3:
                valid |= index.raw
                continue
            base = index.raw.copy()
            # Only a token completing a native close could constrain raw text.
            for token, piece in index.close[head[1]]:
                base[token] = bool(_consume((path,), piece))
            valid |= base
            continue
        if head[0] == "num" and head[2] is None:
            base, candidates = index.number(head)
        elif head[0] == "string" or (
            head[0] == "key" and not head[3] and head[1].extra and head[4] is None
        ):
            valid |= index.text
            close = () if head[0] == "string" else _key_end(head)
            for tail in _expand((close + path[1:],)):
                if not tail:
                    continue
                for x in _first(tail[0], index.string_tails):
                    for token, piece in index.string_tails.get(x, ()):
                        if not valid[token] and _consume((tail,), piece):
                            valid[token] = 1
            continue
        elif head[0] == "key" and head[1].extra:
            base, candidates = _json_end_pieces(index, head)
        else:
            _walk(vocab.byte_trie_root, path, valid)
            continue
        valid |= base
        for token, piece in candidates:
            if not valid[token] and _consume((path,), piece):
                valid[token] = 1
    if 0 <= vocab.dsml_id < vocab.vocab_size:
        valid[vocab.dsml_id] = bool(_consume(state, MARK))
    valid[index.banned] = 0
    for token in reserved:
        if 0 <= token < vocab.vocab_size:
            valid[token] = 0
    return np.frombuffer(np.packbits(valid, bitorder="little").tobytes(), np.int32)


_NUM_PHASES = (
    "start",
    "negative",
    "zero",
    "digit",
    "point",
    "fraction",
    "exp",
    "sign",
    "power",
)
_NATIVE_VOCAB_CACHE: weakref.WeakKeyDictionary[Vocab, _NativeVocabHandle] = (
    weakref.WeakKeyDictionary()
)
_NATIVE_VOCAB_LOCK = threading.Lock()


def _native_schema_lib():
    from vllm.keel.runtime import grammar as _g

    lib = getattr(_g, "_native", None)
    if lib is not None and hasattr(lib, "keel_schema_admission_budget"):
        return lib
    return None


def _pack_u8_bits(arr: np.ndarray) -> bytes:
    return np.packbits(arr, bitorder="little").tobytes()


class _NativeVocabHandle:
    __slots__ = ("lib", "ptr", "_finalizer", "__weakref__")

    def __init__(self, lib, ptr: int) -> None:
        self.lib = lib
        self.ptr = ptr
        self._finalizer = weakref.finalize(self, lib.keel_schema_vocab_destroy, ptr)


class _NativeProgramHandle:
    __slots__ = ("lib", "vocab_handle", "ptr", "_finalizer", "__weakref__")

    def __init__(self, lib, vocab_handle: _NativeVocabHandle, ptr: int) -> None:
        self.lib = lib
        self.vocab_handle = vocab_handle
        self.ptr = ptr
        self._finalizer = weakref.finalize(
            self, _destroy_native_program, lib, ptr, vocab_handle
        )


def _destroy_native_program(lib, ptr: int, _vocab_handle: _NativeVocabHandle) -> None:
    lib.keel_schema_program_destroy(ptr)


def _get_native_vocab(vocab: Vocab) -> _NativeVocabHandle | None:
    lib = _native_schema_lib()
    if lib is None:
        return None
    with _NATIVE_VOCAB_LOCK:
        cached = _NATIVE_VOCAB_CACHE.get(vocab)
        if cached is not None:
            return cached
        handle = _build_native_vocab_locked(lib, vocab)
        if handle is not None:
            _NATIVE_VOCAB_CACHE[vocab] = handle
        return handle


def _build_native_vocab_locked(lib, vocab: Vocab) -> _NativeVocabHandle | None:
    index = _index(vocab)
    edge_offsets, labels, tok_offsets, tok_ids = vocab.packed_trie
    edge_bytes = labels.astype(np.uint8).tobytes()
    num_nodes = len(edge_offsets) - 1
    edge_children = np.arange(1, num_nodes, dtype=np.uint32)
    after_space = []
    spaces = [0]
    for node in spaces:
        for edge in range(edge_offsets[node], edge_offsets[node + 1]):
            if labels[edge] in _SPACE:
                child = edge + 1
                spaces.append(child)
                if any(
                    b not in _SPACE
                    for b in labels[edge_offsets[child] : edge_offsets[child + 1]]
                ):
                    after_space.append(child)

    size = ((vocab.vocab_size + 31) // 32) * 32
    allowed_u8 = np.zeros(size, dtype=np.uint8)
    allowed_u8[: vocab.vocab_size] = 1
    if index.banned.size:
        allowed_u8[index.banned] = 0
    is_banned = np.zeros(vocab.vocab_size, dtype=np.uint8)
    if index.banned.size:
        is_banned[index.banned] = 1

    tok_piece_offsets, tok_piece_bytes = vocab.linker_pieces

    piece_pool = bytearray()
    piece_memo: dict[bytes, tuple[int, int]] = {}

    def intern_piece(b: bytes) -> tuple[int, int]:
        ref = piece_memo.get(b)
        if ref is None:
            ref = (len(piece_pool), len(b))
            piece_pool.extend(b)
            piece_memo[b] = ref
        return ref

    def pack_refs(pairs) -> bytes:
        buf = bytearray(struct.pack("<I", len(pairs)))
        for tok, piece in pairs:
            off, ln = intern_piece(piece)
            buf.extend(struct.pack("<iII", int(tok), off, ln))
        return bytes(buf)

    tails_blobs = [pack_refs(index.string_tails.get(b, ())) for b in range(256)]
    string_ends_blob = pack_refs(index.string_ends)
    name_ends_blob = pack_refs(index.name_ends)
    close_blobs = [pack_refs(index.close.get(k, ())) for k in range(len(END_PARAM))]

    num_blobs = bytearray()
    for is_int in (False, True):
        for phase in _NUM_PHASES:
            key = ("num", is_int, None, phase, b"")
            entry = index.numbers.get(key)
            if entry is None:
                num_blobs.append(0)
            else:
                bits, edges = entry
                num_blobs.append(1)
                num_blobs.extend(_pack_u8_bits(bits))
                num_blobs.extend(pack_refs(edges))

    blob = bytearray()
    blob.extend(
        struct.pack(
            "<IiiIIII",
            vocab.vocab_size,
            vocab.eos_id,
            vocab.dsml_id,
            num_nodes,
            len(edge_children),
            len(tok_ids),
            len(after_space),
        )
    )
    blob.extend(struct.pack("<II", len(MARK_TEXT), len(END_PARAM)))
    blob.extend(MARK_TEXT.encode("utf-32-le"))
    blob.extend(END_PARAM)
    blob.extend(np.asarray(edge_offsets, dtype="<u4").tobytes())
    blob.extend(edge_bytes)
    blob.extend(np.asarray(edge_children, dtype="<u4").tobytes())
    blob.extend(np.asarray(tok_offsets, dtype="<u4").tobytes())
    blob.extend(np.asarray(tok_ids, dtype="<i4").tobytes())
    blob.extend(np.asarray(after_space, dtype="<u4").tobytes())
    blob.extend(_pack_u8_bits(index.raw))
    blob.extend(_pack_u8_bits(index.name))
    blob.extend(_pack_u8_bits(index.string))
    blob.extend(_pack_u8_bits(index.whitespace))
    blob.extend(_pack_u8_bits(index.text))
    blob.extend(_pack_u8_bits(allowed_u8))
    blob.extend(is_banned.tobytes())
    blob.extend(np.asarray(tok_piece_offsets, dtype="<u4").tobytes())
    blob.extend(struct.pack("<I", len(tok_piece_bytes)))
    blob.extend(tok_piece_bytes)
    blob.extend(struct.pack("<I", len(piece_pool)))
    blob.extend(piece_pool)
    for tb in tails_blobs:
        blob.extend(tb)
    blob.extend(string_ends_blob)
    blob.extend(name_ends_blob)
    for cb in close_blobs:
        blob.extend(cb)
    blob.extend(num_blobs)

    raw = bytes(blob)
    ptr = lib.keel_schema_vocab_create_v2(ctypes.c_char_p(raw), len(raw))
    if not ptr:
        return None
    return _NativeVocabHandle(lib, ptr)


def _build_native_program(
    vocab: Vocab, path: tuple, reserved: tuple[int, ...]
) -> _NativeProgramHandle | None:
    vocab_handle = _get_native_vocab(vocab)
    if vocab_handle is None:
        return None
    for op in path:
        if not (
            isinstance(op, bytes)
            or op == _WS
            or (isinstance(op, tuple) and op and op[0] in ("value", "calls"))
        ):
            return None

    strings: list[str] = []
    str_ids: dict[str, int] = {}
    const_jsons: list[bytes] = []
    const_json_ids: dict[bytes, int] = {}
    bounds_list: list[tuple[int | None, int | None]] = []
    bounds_ids: dict[tuple[int | None, int | None], int] = {}
    fields_list: list[tuple[bool, _Fields]] = []
    fields_ids: dict[tuple[bool, int], int] = {}
    arrays_list: list[tuple] = []
    arrays_ids: dict[int, int] = {}
    bodies_list: list[tuple[_Fields, ...]] = []
    bodies_ids: dict[int, int] = {}
    rules_list: list[_Rule] = []
    rules_ids: dict[int, int] = {}

    def intern_str(s: str) -> int:
        idx = str_ids.get(s)
        if idx is None:
            idx = len(strings)
            strings.append(s)
            str_ids[s] = idx
        return idx

    def intern_json(b: bytes) -> int:
        idx = const_json_ids.get(b)
        if idx is None:
            idx = len(const_jsons)
            const_jsons.append(b)
            const_json_ids[b] = idx
        return idx

    def intern_bounds(bd) -> int:
        if bd is None:
            return -1
        idx = bounds_ids.get(bd)
        if idx is None:
            idx = len(bounds_list)
            bounds_list.append(bd)
            bounds_ids[bd] = idx
        return idx

    def visit_rule(rule: _Rule | None) -> int:
        if rule is None:
            return -1
        key = id(rule)
        idx = rules_ids.get(key)
        if idx is not None:
            return idx
        idx = len(rules_list)
        rules_ids[key] = idx
        check_budget(1 + len(rule.entries))
        rules_list.append(rule)
        for kind, data in rule.entries:
            if kind == "object":
                visit_fields(data, False)
            elif kind == "array":
                visit_array(data)
            elif isinstance(data, tuple) and data[0] == "constant":
                if kind == "string":
                    intern_str(data[1])
                else:
                    intern_json(json.dumps(data[1], allow_nan=False).encode())
            elif kind == "integer" and data is not None:
                intern_bounds(data)
        return idx

    def visit_fields(f: _Fields, is_dispatch: bool) -> int:
        key = (is_dispatch, id(f))
        idx = fields_ids.get(key)
        if idx is not None:
            return idx
        idx = len(fields_list)
        fields_ids[key] = idx
        check_budget(1 + len(f.names))
        fields_list.append((is_dispatch, f))
        if is_dispatch:
            for child_tuple in f.children:
                visit_body(child_tuple)
        else:
            for child in f.children:
                visit_rule(child)
            visit_rule(f.extra)
        return idx

    def visit_body(body_tuple: tuple[_Fields, ...]) -> int:
        key = id(body_tuple)
        idx = bodies_ids.get(key)
        if idx is not None:
            return idx
        idx = len(bodies_list)
        bodies_ids[key] = idx
        bodies_list.append(body_tuple)
        for f in body_tuple:
            visit_fields(f, False)
        return idx

    def visit_array(arr: tuple) -> int:
        key = id(arr)
        idx = arrays_ids.get(key)
        if idx is not None:
            return idx
        idx = len(arrays_list)
        arrays_ids[key] = idx
        arrays_list.append(arr)
        prefix, item, _, _ = arr
        for r in prefix:
            visit_rule(r)
        visit_rule(item)
        return idx

    # Walk initial path to collect reachable schema graph
    for op in path:
        if isinstance(op, tuple) and op:
            if op[0] == "value":
                visit_rule(op[1])
            elif op[0] == "calls":
                visit_fields(op[1], True)

    blob = bytearray()
    blob.extend(struct.pack("<I", len(reserved)))
    for tid in reserved:
        blob.extend(struct.pack("<i", int(tid)))

    for literal in (
        OPEN, PARAM, END_INVOKE, END_GROUP, END_PARAM + b"\n", RAW[1:], JSON[1:]
    ):
        blob.extend(struct.pack("<I", len(literal)))
        blob.extend(literal)

    # Strings (u32 codepoints)
    blob.extend(struct.pack("<I", len(strings)))
    for s in strings:
        u32 = s.encode("utf-32-le")
        blob.extend(struct.pack("<I", len(s)))
        blob.extend(u32)

    # Const JSON bytes
    blob.extend(struct.pack("<I", len(const_jsons)))
    for b in const_jsons:
        blob.extend(struct.pack("<I", len(b)))
        blob.extend(b)

    # Bounds (__int128 as (lo:u64, hi:i64))
    def pack_i128(val: int | None) -> tuple[int, int]:
        if val is None:
            return 0, 0
        return val & 0xFFFFFFFFFFFFFFFF, val >> 64

    blob.extend(struct.pack("<I", len(bounds_list)))
    for low, high in bounds_list:
        flags = (1 if low is not None else 0) | (2 if high is not None else 0)
        llo, lhi = pack_i128(low)
        hlo, hhi = pack_i128(high)
        blob.extend(struct.pack("<BQqQq", flags, llo, lhi, hlo, hhi))

    # FieldsDefs
    blob.extend(struct.pack("<I", len(fields_list)))
    for is_dispatch, f in fields_list:
        nf = len(f.names)
        extra_id = -1 if is_dispatch or f.extra is None else rules_ids[id(f.extra)]
        extra_depth = _depth(None if is_dispatch else f.extra)
        blob.extend(struct.pack("<BIiH", int(is_dispatch), nf, extra_id, extra_depth))
        for name, child in zip(f.names, f.children, strict=True):
            if is_dispatch:
                blob.extend(struct.pack("<I", len(name)))
                blob.extend(name)
                cid = bodies_ids[id(child)]
                cdepth = 0
            else:
                u32 = name.encode("utf-32-le")
                blob.extend(struct.pack("<I", len(name)))
                blob.extend(u32)
                cid = -1 if child is None else rules_ids[id(child)]
                cdepth = _depth(child)
            blob.extend(struct.pack("<iH", cid, cdepth))
        bwords = (nf + 63) // 64
        if bwords:
            for w in range(bwords):
                blob.extend(struct.pack("<Q", (f.required >> (64 * w)) & 0xFFFFFFFFFFFFFFFF))
            for w in range(bwords):
                blob.extend(struct.pack("<Q", (f.possible >> (64 * w)) & 0xFFFFFFFFFFFFFFFF))

    # ArrayDefs
    blob.extend(struct.pack("<I", len(arrays_list)))
    for prefix, item, low, high in arrays_list:
        blob.extend(struct.pack("<I", len(prefix)))
        for r in prefix:
            blob.extend(struct.pack("<iH", -1 if r is None else rules_ids[id(r)], _depth(r)))
        blob.extend(
            struct.pack(
                "<iHIBI",
                -1 if item is None else rules_ids[id(item)],
                _depth(item),
                low,
                int(high is not None),
                0 if high is None else high,
            )
        )

    # BodyDefs
    blob.extend(struct.pack("<I", len(bodies_list)))
    for body_tuple in bodies_list:
        blob.extend(struct.pack("<I", len(body_tuple)))
        for f in body_tuple:
            blob.extend(struct.pack("<I", fields_ids[(False, id(f))]))

    # RuleDefs
    blob.extend(struct.pack("<I", len(rules_list)))
    for rule in rules_list:
        blob.extend(struct.pack("<HHI", rule.depth, rule.threshold, len(rule.entries)))
        for kind, data in rule.entries:
            md = _minimum_depth(kind, data)
            if kind == "quoted":
                ek, did = 1, -1
            elif isinstance(data, tuple) and data[0] == "constant":
                if kind == "string":
                    ek, did = 8, str_ids[data[1]]
                else:
                    ek, did = 9, const_json_ids[json.dumps(data[1], allow_nan=False).encode()]
            elif kind == "string":
                ek, did = 0, -1
            elif kind == "null":
                ek, did = 2, -1
            elif kind == "boolean":
                ek, did = 3, -1
            elif kind == "number":
                ek, did = 4, -1
            elif kind == "integer":
                ek, did = 5, intern_bounds(data)
            elif kind == "object":
                ek, did = 6, fields_ids[(False, id(data))]
            elif kind == "array":
                ek, did = 7, arrays_ids[id(data)]
            else:
                return None
            blob.extend(struct.pack("<BiH", ek, did, md))

    # Initial path
    blob.extend(struct.pack("<I", len(path)))
    for op in path:
        if isinstance(op, bytes):
            blob.extend(struct.pack("<BI", 0, len(op)))
            blob.extend(op)
        elif op == _WS:
            blob.append(1)
        elif op[0] == "value":
            blob.extend(struct.pack("<BIB", 2, rules_ids[id(op[1])], int(op[2])))
        elif op[0] == "calls":
            blob.extend(struct.pack("<BIB", 3, fields_ids[(True, id(op[1]))], int(op[2])))

    check_budget()
    if len(blob) > 8 << 20:
        raise CompileLimit("native schema blob exceeds budget")
    raw = bytes(blob)
    ptr = vocab_handle.lib.keel_schema_program_create(
        vocab_handle.ptr, ctypes.c_char_p(raw), len(raw)
    )
    if not ptr:
        raise CompileLimit("native schema construction failed")
    return _NativeProgramHandle(vocab_handle.lib, vocab_handle, ptr)


class SchemaProgram:
    """A schema-dependent continuation graph with lazy token masks."""

    def __init__(self, vocab, path, *, response=False, use_native: bool = True):
        # A native handle is process-local. Retain the already linked rules
        # for continuations without keeping per-session matcher state.
        self.portable_path = path
        self.loops = _index(vocab).loops
        self.vocab = vocab
        self._words = (vocab.vocab_size + 31) // 32
        reserved = (
            (vocab.dsml_id, vocab.think_start_id, vocab.think_end_id)
            if response
            else ()
        )
        self.reserved = reserved
        self._native_prog = (
            _build_native_program(vocab, path, reserved) if use_native else None
        )
        if self._native_prog is not None:
            self._native_initial = int(
                self._native_prog.lib.keel_schema_initial_state(self._native_prog.ptr)
            )
            self.initial = self._native_initial
            self.mask = self._native_mask
        else:
            self._native_initial = 0
            self.initial = _expand((path,))
            self.mask = lru_cache(maxsize=128)(
                lambda state: _row(vocab, state, reserved)
            )

    def _native_mask(self, state_id: int) -> np.ndarray:
        out = np.empty(self._words, dtype=np.int32)
        self._fill_native_mask(state_id, out)
        return out

    def _fill_native_mask(self, state_id: int, out_row: np.ndarray) -> tuple[int, int]:
        count = ctypes.c_int32()
        forced = ctypes.c_int32()
        rc = self._native_prog.lib.keel_schema_fill_mask(
            self._native_prog.ptr,
            state_id,
            out_row.ctypes.data,
            ctypes.byref(count),
            ctypes.byref(forced),
        )
        if rc == -2:
            raise CompileLimit("native mask expansion exceeds budget")
        if rc != 0:
            raise RuntimeError("native schema mask computation failed")
        return int(count.value), int(forced.value)

    def warm_initial_mask(self, replay_tokens: tuple[int, ...] = ()) -> bool:
        """Pre-populate the initial (and optional handoff prefix) mask off the hot path.

        Returns True iff the resulting state after replaying ``replay_tokens`` is
        non-terminated and inside an O(1) self-loop (``OP_STRING`` / ``OP_RAW``).
        """
        remaining = check_budget()
        if self._native_prog is None or remaining == float("inf"):
            return self._warm(replay_tokens)
        set_budget = self._native_prog.lib.keel_schema_admission_budget
        set_budget(max(1, int(remaining * 1e9)))
        try:
            return self._warm(replay_tokens)
        finally:
            set_budget(0)

    def _warm(self, replay_tokens):
        m = self.session()
        m.mask()
        for tok in replay_tokens:
            check_budget()
            if not m.accept_token(int(tok)):
                return False
            if not m.is_terminated():
                m.mask()
        return not m.is_terminated() and m.self_loop() is not None

    def session(self):
        if self._native_prog is not None:
            return _NativeMatcher(self, self._native_initial)
        return _Matcher(self, self.initial)

    def memory_size_bytes(self) -> int:
        """Report live C++ program heap usage when native, or Python LRU mask budget."""
        prog = self._native_prog
        if prog is not None:
            fn = getattr(prog.lib, "keel_schema_program_memory_bytes", None)
            if fn is not None:
                return int(fn(prog.ptr))
        return 128 * ((self.vocab.vocab_size + 31) // 32) * 4


class _NativeMatcher:
    """GIL-free C++20 cursor over an immutable SchemaProgram."""

    __slots__ = ("program", "_prog_handle", "state", "_loop")

    def __init__(
        self,
        program: SchemaProgram,
        state: int | None,
        *,
        _retain: bool = True,
    ):
        self.program = program
        self._prog_handle = program._native_prog
        self.state = state
        self._loop = None
        if _retain and state is not None and self._prog_handle is not None:
            retain = getattr(self._prog_handle.lib, "keel_schema_state_retain", None)
            if retain is not None:
                retain(self._prog_handle.ptr, state)

    def __del__(self) -> None:
        state = getattr(self, "state", None)
        handle = getattr(self, "_prog_handle", None)
        if state is not None and handle is not None and handle._finalizer.alive:
            self.state = None
            release = getattr(handle.lib, "keel_schema_state_release", None)
            if release is not None:
                release(handle.ptr, state)

    def fork(self) -> _NativeMatcher:
        return _NativeMatcher(self.program, self.state)

    def self_loop(self):
        if not self.state:
            return None
        if self._loop is not None:
            return self._loop
        prog = self.program._native_prog
        kind = prog.lib.keel_schema_self_loop_kind(prog.ptr, self.state)
        if kind == 1:
            self._loop = self.program.loops[("string",)]
        elif kind == 2:
            self._loop = self.program.loops[("raw", 0)]
        return self._loop

    def mask(self) -> np.ndarray:
        if not self.state:
            raise RuntimeError("schema matcher terminated")
        return self.program._native_mask(self.state)

    def fill_mask_into(self, out_row: np.ndarray) -> tuple[int, int]:
        if not self.state:
            raise RuntimeError("schema matcher terminated")
        return self.program._fill_native_mask(self.state, out_row)

    def preview_tail(
        self,
        draft_tokens: np.ndarray,
        n_drafts: int,
        vocab_begin: int,
        local_w: int,
        out_masks: np.ndarray,
        out_active: np.ndarray,
        out_forced: np.ndarray,
    ) -> int:
        if not self.state or n_drafts <= 0:
            return 0
        prog = self.program._native_prog
        done = prog.lib.keel_schema_preview_tail(
            prog.ptr,
            self.state,
            draft_tokens.ctypes.data,
            n_drafts,
            vocab_begin,
            local_w,
            out_masks.ctypes.data,
            out_active.ctypes.data,
            out_forced.ctypes.data,
        )
        if done < 0:
            raise RuntimeError("native schema tail preview failed")
        return int(done)

    def is_terminated(self) -> bool:
        return self.state is None

    def accept_token(self, token: int) -> bool:
        if not self.state:
            return False
        prog = self._prog_handle
        old = self.state
        token = int(token)
        if not 0 <= token < self.program.vocab.vocab_size:
            return False
        if self._loop is not None and self._loop[token >> 3] & (1 << (token & 7)):
            return True
        nxt = prog.lib.keel_schema_accept_token(prog.ptr, old, token)
        if nxt == -2:
            raise CompileLimit("native replay expansion exceeds budget")
        if nxt < 0:
            return False
        self.state = None if nxt == 0 else int(nxt)
        if nxt != old:
            self._loop = None
        release = getattr(prog.lib, "keel_schema_state_release", None)
        if release is not None:
            release(prog.ptr, old)
        return True


class _Matcher:
    __slots__ = "program", "state"

    def __init__(self, program, state):
        self.program = program
        self.state = state

    def fork(self):
        return _Matcher(self.program, self.state)

    def self_loop(self):
        if self.state and len(self.state) == 1:
            path = next(iter(self.state))
            if path:
                return self.program.loops.get(path[0])
        return None

    def mask(self):
        return self.program.mask(self.state)

    def is_terminated(self):
        return self.state is None

    def accept_token(self, token: int) -> bool:
        v = self.program.vocab
        if (
            self.state is None
            or not 0 <= token < v.vocab_size
            or token in v.default_banned_ids
            or token in self.program.reserved
        ):
            return False
        if token == v.eos_id:
            if () not in self.state:
                return False
            self.state = None
            return True
        piece = v.decoded_tokens[token]
        if token == v.dsml_id:
            piece = MARK
        elif not piece or MARK in piece:
            return False
        nxt = _consume(self.state, piece)
        if not nxt:
            return False
        if () in nxt and nxt == {(), (_WS,)}:
            # Whitespace fused into the closing token is legal. Do not
            # open another unconstrained run of trailing whitespace.
            nxt = frozenset(((),))
        self.state = nxt
        return True


TOOLS_SCHEMA = hashlib.sha256(b"vendor.deepseek_v41.tools.v1").digest()
TOOLS_CAPABILITY = f"custom:1:{TOOLS_SCHEMA.hex()}:524288"


def decode_tools(payload: str) -> dict:
    try:
        value = json.loads(payload)
    except RecursionError as exc:
        raise ValueError("tool declaration too deeply nested") from exc
    if not isinstance(value, dict):
        raise ValueError("expected a tool declaration object")
    return dict(type="deepseek_v41_tools", payload=payload)


CONSTRAINT_PLUGINS = {TOOLS_CAPABILITY: decode_tools}


def compile_payload(vocab, kind, payload, *, plan_only=False):
    if kind in ("deepseek_v41_tools", "json_schema"):
        try:
            value = json.loads(payload)
        except RecursionError as exc:
            raise CompileLimit("tool declaration depth exceeds budget") from exc
        if kind == "json_schema":
            check_schema(value)
        if isinstance(value, dict):
            return compile_schema(vocab, kind, value, plan_only=plan_only)
    return None


def _compile_fallback(vocab, primary, kind, payload):
    if primary != "deepseek_v41_tools" or kind != "json_schema":
        return None
    schema = json.loads(payload)
    if not isinstance(schema, dict):
        raise ValueError("expected a JSON schema object")
    return compile_declaration(vocab, schema, plan_only=False, response=True)


def _response_program(vocab, rule):
    return SchemaProgram(vocab, (_WS, ("value", rule, False), _WS), response=True)


def compile_schema(
    vocab: Vocab, kind: str, payload: dict, *, plan_only: bool = False
) -> SchemaProgram | Plan | None:
    """Compile one post-activation language with no dependence on prior text."""
    if kind == "json_schema":
        from .schema_response import compile_response

        return compile_response(
            vocab, payload, host_factory=None if plan_only else _response_program
        )
    if kind != "deepseek_v41_tools":
        raise ValueError("unsupported constraint format")
    return compile_declaration(vocab, payload, plan_only=plan_only)


def _warm_tables(vocab: Vocab, replica_only: bool) -> None:
    from .schema_response import _extra_json_base, _string_body

    warm_compiler(vocab)
    _string_body(vocab)
    _extra_json_base(vocab, True)
    if not replica_only:
        _index(vocab)
        _get_native_vocab(vocab)


register_host(Vocab, SchemaProgram, export_schema, import_schema)
GrammarBackend(
    compile_payload=compile_payload,
    compile_fallback=_compile_fallback,
    compile_limits={"deepseek_v41_tools": TOOL_TIMEOUT},
    close=close_compiler,
    schema_host=_response_program,
    warmup=_warm_tables,
    plan_identity=f"{Vocab.__module__}.Plan",
).register(Vocab)
