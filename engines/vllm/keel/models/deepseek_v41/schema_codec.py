# SPDX-License-Identifier: Apache-2.0
"""Portable linked rule graph for JSON and DSML host cursors."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

from vllm.keel.runtime import portable
from vllm.keel.runtime.schema_plan import _MAX_DEPTH, _WS, _Fields, _kind, _Rule

_LIMIT = 8 << 20
_MAX_NODES = 65536
_MAX_TOOLS = 1024


@lru_cache(maxsize=1)
def _abi():
    h = hashlib.sha256()
    for name in ("schema_codec.py", "schema_tools.py", "schema_response.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    return h.hexdigest()


def export_schema(program):
    """Number the linked nodes once, including shared and recursive children."""
    path = program.portable_path
    rule_ids = {}
    field_ids = {}
    rules = []
    fields = []

    def rule(r):
        if r is None:
            return None
        if r not in rule_ids:
            rule_ids[r] = len(rules)
            rules.append(r)
        return rule_ids[r]

    def field(f):
        if f not in field_ids:
            field_ids[f] = len(fields)
            fields.append(f)
        return field_ids[f]

    def entry(kind, data):
        if kind == "object":
            data = field(data)
        elif kind == "array":
            prefix, item, low, high = data
            data = [[rule(r) for r in prefix], rule(item), low, high]
        return [kind, data]

    if len(path) == 3 and path[0] == path[2] == _WS and path[1][0] == "value":
        root = ["json", rule(path[1][1])]
    elif path[:-1] in ((), (b" calls>\n",)) and path[-1][0] == "calls":
        _, dispatch, parallel = path[-1]
        root = [
            "dsml",
            len(path) == 1,
            parallel,
            [
                [name.decode(), [field(f) for f in body]]
                for name, body in zip(dispatch.names, dispatch.children, strict=True)
            ],
        ]
    else:
        raise ValueError("unsupported host grammar path")

    rule_rows, field_rows = [], []
    while len(rule_rows) < len(rules) or len(field_rows) < len(fields):
        while len(rule_rows) < len(rules):
            r = rules[len(rule_rows)]
            rule_rows.append([r.depth, r.threshold, [entry(*e) for e in r.entries]])
        while len(field_rows) < len(fields):
            f = fields[len(field_rows)]
            field_rows.append(
                [
                    list(f.names),
                    [rule(r) for r in f.children],
                    hex(f.required),
                    hex(f.possible),
                    rule(f.extra),
                ]
            )
    result = [_abi(), program._native_prog is not None, root, rule_rows, field_rows]
    portable.encode(result, _LIMIT)
    return result


def import_schema(vocab, payload):
    """Resolve only typed, local references before allocating native state."""
    from .schema_plan import SchemaProgram

    portable.encode(payload, _LIMIT)
    abi, native, root, rows, field_rows = payload
    if (
        abi != _abi()
        or type(native) is not bool
        or len(rows) + len(field_rows) > _MAX_NODES
    ):
        raise ValueError("invalid host program size")
    rules = [_Rule() for _ in rows]
    fields = []
    remaining = _MAX_NODES

    def charge(n):
        nonlocal remaining
        remaining -= n
        if remaining < 0:
            raise ValueError("oversized host grammar graph")

    def rule(i):
        return None if i is None else rules[portable.uint(i, 32)]

    for names, children, required, possible, extra in field_rows:
        n = len(names)
        charge(n + 1)
        if (
            not isinstance(names, list)
            or n != len(children)
            or not all(isinstance(k, str) for k in names)
            or names != sorted(set(names))
        ):
            raise ValueError("invalid host grammar fields")
        bits = []
        for number in (required, possible):
            if not isinstance(number, str) or len(number) > 2 + (n + 3) // 4 + 1:
                raise ValueError("invalid field mask")
            mask = int(number, 16)
            if mask < 0 or mask.bit_length() > n:
                raise ValueError("invalid field mask")
            bits.append(mask)
        f = _Fields(tuple(names), tuple(map(rule, children)), bits[0], rule(extra))
        if bits[1] & ~f.possible or f.required & ~bits[1]:
            raise ValueError("invalid possible fields")
        f.possible = bits[1]
        fields.append(f)

    def decode(kind, data):
        if kind == "object":
            obj = fields[portable.uint(data, 32)]
            charge(len(obj.names))
            return obj
        if kind == "array":
            prefix, item, low, high = data
            charge(len(prefix))
            if portable.uint(low, 32) > 4096 or (
                high is not None and not low <= portable.uint(high, 32) <= 4096
            ):
                raise ValueError("invalid array bounds")
            return tuple(map(rule, prefix)), rule(item), low, high
        if kind not in {"string", "null", "boolean", "number", "integer", "quoted"}:
            raise ValueError("invalid scalar rule")
        if data is None:
            return None
        tag, value = data
        if tag == "constant" and _kind(value) == kind:
            return tag, value
        if kind == "integer" and all(
            x is None or type(x) is int and -(1 << 64) <= x <= 1 << 64
            for x in (tag, value)
        ):
            return tag, value
        raise ValueError("invalid scalar payload")

    for r, (depth, threshold, entries) in zip(rules, rows, strict=True):
        charge(1 + len(entries))
        if (
            portable.uint(depth, 16) > _MAX_DEPTH + 1
            or portable.uint(threshold, 16) > _MAX_DEPTH
        ):
            raise ValueError("invalid rule depth")
        r.depth, r.threshold = depth, threshold
        r.entries = [(kind, decode(kind, data)) for kind, data in entries]

    response = root[0] == "json"
    if response:
        _, first = root
        path = (_WS, ("value", rules[portable.uint(first, 32)], False), _WS)
    else:
        tag, prefilled, parallel, calls = root
        if (
            tag != "dsml"
            or type(prefilled) is not bool
            or type(parallel) is not bool
            or not 0 < len(calls) <= _MAX_TOOLS
        ):
            raise ValueError("invalid DSML policy")
        names = tuple(name.encode() for name, _ in calls)
        if names != tuple(sorted(set(names))) or not all(
            n.endswith(b'">\n') for n in names
        ):
            raise ValueError("invalid DSML dispatch")
        bodies = []
        for _, body in calls:
            charge(len(body))
            if not body:
                raise ValueError("empty DSML dispatch body")
            bodies.append(tuple(fields[portable.uint(i, 32)] for i in body))
        dispatch = _Fields(names, tuple(bodies), 0, None)
        path = (() if prefilled else (b" calls>\n",)) + (("calls", dispatch, parallel),)
    program = SchemaProgram(vocab, path, response=response, use_native=native)
    if native != (program._native_prog is not None):
        raise ValueError("incompatible host matcher implementation")
    return program
