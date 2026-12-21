# SPDX-License-Identifier: Apache-2.0
"""JSON Schema rules and lowering of bounded responses to CSR plans."""

from __future__ import annotations

import json
import math
from copy import copy
from functools import cached_property, lru_cache

from .compile_budget import CompileLimit, check_budget
from .constraint_plan import Vocab
from .schema_nodes import SingleParameter

_MAX_DEPTH = 255
_WS = ("ws",)
_SPACE = b" \n\r\t"
_HEX = b"0123456789abcdefABCDEF"
_TYPES = frozenset({"string", "object", "array", "number", "null", "boolean"})
_BOUNDS = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}
_ALLOWED = _BOUNDS | {
    "type",
    "properties",
    "required",
    "additionalProperties",
    "prefixItems",
    "items",
    "additionalItems",
    "minItems",
    "maxItems",
    "anyOf",
    "oneOf",
    "const",
    "enum",
    "$ref",
    "$defs",
    "definitions",
    "$schema",
    "$id",
    "title",
    "description",
    "default",
    "examples",
    "example",
    "format",
    "$comment",
    "deprecated",
    "readOnly",
    "writeOnly",
}


def _kind(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, int):
        return "integer"
    if not math.isfinite(value):
        raise ValueError("nonfinite JSON number")
    return "integer" if value.is_integer() else "number"


def _types(schema):
    kind = schema.get("type")
    if kind is None:
        if schema.keys() & {"properties", "required", "additionalProperties"}:
            return {"object"}
        if schema.keys() & {
            "items",
            "prefixItems",
            "additionalItems",
            "minItems",
            "maxItems",
        }:
            return {"array"}
        return _TYPES
    kinds = {kind} if isinstance(kind, str) else set(kind)
    if not kinds or kinds - _TYPES - {"integer"}:
        raise ValueError("invalid schema type")
    return kinds


def _matches(kinds, value):
    t = _kind(value)
    return t in kinds or (t == "integer" and "number" in kinds)


def _constants(spec):
    if "const" in spec:
        return [spec["const"]]
    return spec.get("enum")


def _same(x, y):
    if type(x) is not type(y):
        return type(x) in (int, float) and type(y) in (int, float) and x == y
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(_same(i, j) for i, j in zip(x, y))
    return x == y


def _exclusive(a, b):
    if a is True or b is True:
        return False

    def types(spec):
        return {"number" if t == "integer" else t for t in _types(spec)}

    if types(a).isdisjoint(types(b)):
        return True

    def separate(x, y):
        if not isinstance(x, dict) or not isinstance(y, dict):
            return False
        left, right = _constants(x), _constants(y)
        if left and right:
            # Charge the Cartesian product before testing branch disjointness.
            check_budget((len(left) * len(right) + 63) // 64)
        return left and right and all(not _same(i, j) for i in left for j in right)

    if separate(a, b):
        return True
    if types(a) == types(b) == {"object"}:
        for name in set(a.get("required", [])) & set(b.get("required", [])):
            if separate(
                a.get("properties", {}).get(name), b.get("properties", {}).get(name)
            ):
                return True
    return False


def _constant_schema(value):
    # Compound constants preserve insignificant whitespace and field order.
    if isinstance(value, dict):
        return {
            "properties": {k: {"const": v} for k, v in value.items()},
            "required": list(value),
            "additionalProperties": False,
        }
    if isinstance(value, list):
        return {
            "prefixItems": [{"const": v} for v in value],
            "minItems": len(value),
            "items": False,
        }
    return None


class _Fields:
    def __init__(self, names, children, required, extra):
        self.names = names
        self.children = children
        self.required = required
        self.extra = extra
        self.possible = sum(1 << i for i, child in enumerate(children) if child)
        self.root = (0, len(names), 0) if names else None

    @cached_property
    def edges(self):
        names = self.names
        # A trie cursor is a span in sorted property names. Descending only
        # changes three integers, including for long shared prefixes. Spans
        # and transitions do not depend on the set already emitted.
        @lru_cache(maxsize=256)
        def edges(cursor):
            begin, end, depth = cursor
            branches = {}
            for i in range(begin, end):
                if depth < len(names[i]):
                    c = names[i][depth]
                    first = branches[c][0] if c in branches else i
                    branches[c] = (first, i + 1, depth + 1)
            return branches

        return edges


def _live(cursor, bits):
    if cursor is None:
        return False
    start, stop, _ = cursor
    return bool((bits >> start) & ((1 << (stop - start)) - 1))


def _depth(rule):
    return rule.depth if rule is not None else _MAX_DEPTH + 1


def _minimum_depth(kind, data):
    if kind == "object":
        return 1 + max(
            (
                _depth(c)
                for i, c in enumerate(data.children)
                if data.required & (1 << i)
            ),
            default=0,
        )
    if kind == "array":
        prefix, item, low, _ = data
        return 1 + max(
            _depth(item) if low > len(prefix) else 0,
            max(map(_depth, prefix[:low]), default=0),
        )
    return 0


class _Rule:
    def __init__(self):
        self.entries = []
        self.depth = _MAX_DEPTH + 1
        self.width = 0

    def bounded(self, remaining):
        # Filter before exposing the first byte of a key, comma or container.
        # A committed prefix must have a completion within the depth budget.
        for kind, data in self.entries:
            if _minimum_depth(kind, data) > remaining:
                continue
            if kind == "object":
                possible = sum(
                    1 << i
                    for i, child in enumerate(data.children)
                    if _depth(child) < remaining
                )
                extra = data.extra if _depth(data.extra) < remaining else None
                if possible != data.possible or extra is not data.extra:
                    data = copy(data)
                    data.possible, data.extra = possible, extra
            elif kind == "array":
                prefix, item, low, high = data
                limit = next(
                    (i for i, child in enumerate(prefix) if _depth(child) >= remaining),
                    len(prefix) if _depth(item) >= remaining else None,
                )
                if limit is not None and (high is None or limit < high):
                    data = prefix, item, low, limit
            yield kind, data

    def freeze(self):
        self.entries = list(dict.fromkeys(self.bounded(_MAX_DEPTH)))
        # Shallow values reuse the same rows regardless of nesting.
        self.threshold = 0
        for kind, data in self.entries:
            if kind == "object":
                children = (*data.children, data.extra)
            elif kind == "array":
                children = (*data[0], data[1])
            else:
                continue
            self.threshold = max(self.threshold, 1)
            for child in children:
                if _depth(child) < _MAX_DEPTH:
                    self.threshold = max(self.threshold, child.depth + 1)

    def at(self, path):
        if len(path) + self.threshold <= _MAX_DEPTH:
            return self.entries
        enclosing = sum(
            op[0] == "array" or op[0] == "fields" and not op[3] for op in path
        )
        return self.bounded(_MAX_DEPTH - enclosing)


class _Compiler:
    def __init__(self, root):
        self.root = root
        self.rules = {}
        self.unions = {}
        self.expanded = 0

    def expand(self, rule, active):
        # Only unions inline child entries. Object and array edges reference a
        # rule by identity and consume an input delimiter before entering it.
        if rule not in self.unions:
            return
        if len(active) > 96:
            raise CompileLimit("schema union depth exceeds budget")
        if rule in active:
            raise ValueError("cyclic schema union")
        active.add(rule)
        types, children = self.unions[rule]
        entries = {}
        for child in children:
            self.expand(child, active)
            rule.width += child.width
            self.expanded += child.width
            if self.expanded > 32768 or rule.width > 4096:
                raise CompileLimit("schema union expansion exceeds budget")
            for kind, data in child.entries:
                if kind in types or (kind == "integer" and "number" in types):
                    entries[kind, data] = None
                elif kind == "number" and "integer" in types and data is None:
                    entries["integer", None] = None
        if not entries:
            raise ValueError("schema union admits no values")
        rule.entries = list(entries)
        active.remove(rule)
        del self.unions[rule]

    def build(self):
        root = self.rule(self.root)
        while self.unions:
            self.expand(next(iter(self.unions)), set())
        # Least required nesting is a fixed point over recursive references.
        # Entries with no finite completion never become reachable.
        rules = [rule for _, rule in self.rules.values()]
        changed = True
        while changed:
            check_budget(1 + len(rules))
            changed = False
            for rule in reversed(rules):
                if rule.depth:
                    depth = min(_minimum_depth(*entry) for entry in rule.entries)
                    if depth < rule.depth:
                        rule.depth = depth
                        changed = True
        if _depth(root) > _MAX_DEPTH:
            raise ValueError("schema cannot generate a finite value")
        for rule in rules:
            check_budget(len(rule.entries))
            rule.freeze()
        return root

    def resolve(self, schema):
        seen = set()
        while isinstance(schema, dict) and "$ref" in schema:
            check_budget()
            if len(seen) >= 96:
                raise CompileLimit("schema reference depth exceeds budget")
            ref = schema["$ref"]
            if (
                not isinstance(ref, str)
                or ref in seen
                or (ref != "#" and not ref.startswith("#/"))
            ):
                raise ValueError("expected productive local schema reference")
            if schema.keys() & (
                _ALLOWED
                - {
                    "$ref",
                    "$defs",
                    "definitions",
                    "$id",
                    "$schema",
                    "$comment",
                    "description",
                    "title",
                    "default",
                    "examples",
                }
            ):
                raise ValueError("validation siblings of $ref are unsupported")
            seen.add(ref)
            schema = self.root
            for key in ref.split("/")[1:]:
                key = key.replace("~1", "/").replace("~0", "~")
                try:
                    schema = (
                        schema[int(key)] if isinstance(schema, list) else schema[key]
                    )
                except (TypeError, ValueError, IndexError, KeyError) as exc:
                    raise ValueError("unresolved schema reference") from exc
        return schema

    def rule(self, schema, depth=0):
        check_budget()
        schema = self.resolve(schema)
        if schema is False:
            return None
        if id(schema) in self.rules:
            return self.rules[id(schema)][1]
        if depth > 96:
            raise CompileLimit("schema rule depth exceeds budget")
        if schema is not True and not isinstance(schema, dict):
            raise ValueError("invalid schema")
        rule = _Rule()
        self.rules[id(schema)] = schema, rule
        self.populate(rule, {} if schema is True else schema, depth + 1)
        if not rule.entries and rule not in self.unions:
            raise ValueError("schema admits no values")
        return rule

    def populate(self, rule, spec, depth):
        unknown = [k for k in spec if k not in _ALLOWED and not k.startswith("x-")]
        if unknown:
            raise ValueError(f"unsupported schema keywords {unknown}")
        types = _types(spec)
        if "oneOf" in spec or "anyOf" in spec:
            if "oneOf" in spec and "anyOf" in spec:
                raise ValueError("combined oneOf and anyOf")
            if spec.keys() & (
                _BOUNDS
                | {
                    "const",
                    "enum",
                    "properties",
                    "additionalProperties",
                    "required",
                    "items",
                    "prefixItems",
                    "minItems",
                    "maxItems",
                }
            ):
                raise ValueError("unions with sibling assertions are unsupported")
            branches = spec.get("oneOf", spec.get("anyOf"))
            if not isinstance(branches, list):
                raise ValueError("invalid schema union")
            if len(branches) > (128 if "oneOf" in spec else 4096):
                raise CompileLimit("excessively wide schema union")
            variants = []
            for branch in branches:
                branch = self.resolve(branch)
                if branch is not False:
                    variants.append(branch)
            if "oneOf" in spec:
                for i, left in enumerate(variants):
                    for right in variants[i + 1 :]:
                        if not _exclusive(left, right):
                            raise ValueError("oneOf branches must be disjoint")
            children = tuple(self.rule(branch, depth) for branch in variants)
            self.unions[rule] = types, children
            return
        bounds = self.bounds(spec)
        if "enum" in spec and (
            not isinstance(spec["enum"], list) or not 0 < len(spec["enum"]) <= 4096
        ):
            raise ValueError("invalid or excessively large enum")
        values = _constants(spec)
        if values is not None:
            rule.width = len(values)
            for value in values:
                if not _matches(types, value):
                    continue
                if (
                    "const" in spec
                    and "enum" in spec
                    and not any(_same(value, v) for v in spec["enum"])
                ):
                    continue
                if bounds and not _in_bounds(value, bounds):
                    continue
                literal = _constant_schema(value)
                if literal is not None:
                    if spec.keys() & {
                        "properties",
                        "required",
                        "additionalProperties",
                        "items",
                        "prefixItems",
                        "minItems",
                        "maxItems",
                    }:
                        raise ValueError("compound constant with sibling constraints")
                    rule.entries.extend(self.rule(literal, depth).entries)
                else:
                    kind = _kind(value)
                    if kind == "integer":
                        value = int(value)
                    rule.entries.append((kind, ("constant", value)))
            return
        # Width counts integer and nonintegral numeric alternatives separately,
        # including branches that collapse to the same rule after intersection.
        rule.width = len(types | {"integer"}) if "number" in types else len(types)
        for kind in sorted(types):
            if kind == "object":
                required = set(spec.get("required", ()))
                fields = dict(spec.get("properties", {}))
                extra = spec.get("additionalProperties", True)
                for name in sorted(required):
                    fields.setdefault(name, extra)
                names = tuple(sorted(fields))
                children = tuple(self.rule(fields[name], depth) for name in names)
                bits = sum(1 << i for i, key in enumerate(names) if key in required)
                data = _Fields(names, children, bits, self.rule(extra, depth))
                if bits & ~data.possible:
                    raise ValueError("required field is prohibited")
            elif kind == "array":
                items = spec.get("items", True)
                if isinstance(items, list):
                    prefix = items
                    items = spec.get("additionalItems", True)
                else:
                    prefix = spec.get("prefixItems", ())
                low = spec.get("minItems", 0)
                high = spec.get("maxItems")
                if not 0 <= low <= 4096 or high is not None and not low <= high <= 4096:
                    raise ValueError("invalid array limits")
                prefix = tuple(self.rule(s, depth) for s in prefix)
                if None in prefix:
                    high = min(
                        prefix.index(None), high if high is not None else len(prefix)
                    )
                if items is False:
                    high = min(len(prefix), high if high is not None else len(prefix))
                if high is not None and low > high:
                    raise ValueError("impossible array length")
                data = (prefix, self.rule(items, depth), low, high)
            elif kind == "integer":
                data = bounds
            else:
                data = None
            rule.entries.append((kind, data))

    @staticmethod
    def bounds(spec):
        if not spec.keys() & _BOUNDS:
            return None
        if _types(spec) != {"integer"}:
            raise ValueError("only integer bounds are supported")
        if any(
            _kind(spec[k]) != "integer" or not -(1 << 63) <= spec[k] < 1 << 64
            for k in spec.keys() & _BOUNDS
        ):
            raise ValueError("integer bounds expected")
        lows = [
            int(spec[k]) + int(k == "exclusiveMinimum")
            for k in ("minimum", "exclusiveMinimum")
            if k in spec
        ]
        highs = [
            int(spec[k]) - int(k == "exclusiveMaximum")
            for k in ("maximum", "exclusiveMaximum")
            if k in spec
        ]
        low, high = max(lows, default=None), min(highs, default=None)
        if low is not None and high is not None and low > high:
            raise ValueError("impossible integer bounds")
        return low, high


def _in_bounds(n, bounds):
    low, high = bounds
    return (low is None or low <= n) and (high is None or high >= n)


def _possible(prefix, bounds):
    low, high = bounds
    if prefix.startswith(b"-"):
        low, high = (
            -high if high is not None else None,
            -low if low is not None else None,
        )
        prefix = prefix[1:]
    if not prefix:
        return high is None or high >= 0
    if prefix == b"0":
        return _in_bounds(0, bounds)
    if high is None:
        return True
    if len(prefix) > len(str(high)):
        return False
    lower = upper = int(prefix)
    while lower <= high:
        if low is None or upper >= low:
            return True
        lower *= 10
        upper = upper * 10 + 9
    return False


def _number_complete(head):
    _, _, bounds, phase, prefix = head
    return phase in {"zero", "digit", "fraction", "power"} and (
        bounds is None or _in_bounds(int(prefix), bounds)
    )


def _digit(head, char):
    _, integer, bounds, phase, prefix = head
    if 48 <= char <= 57 and phase != "zero":
        if phase in {"point", "fraction"}:
            phase = "fraction"
        elif phase in {"exp", "sign", "power"}:
            phase = "power"
        else:
            phase = "zero" if phase != "digit" and char == 48 else "digit"
    elif phase == "start" and char == 45:
        phase = "negative"
    elif not integer and phase in {"zero", "digit"} and char == 46:
        phase = "point"
    elif not integer and phase in {"zero", "digit", "fraction"} and char in b"eE":
        phase = "exp"
    elif phase == "exp" and char in b"+-":
        phase = "sign"
    else:
        return None
    if bounds is not None:
        prefix += bytes([char])
        if not _possible(prefix, bounds):
            return None
        # With an open upper bound, retaining the whole number would make
        # an unlimited sequence of digits consume unlimited matcher memory.
        low, high = bounds
        if phase == "digit" and (
            prefix[0] == 45
            and low is None
            and (high is None or int(prefix) <= high)
            or prefix[0] != 45
            and high is None
            and (low is None or int(prefix) >= low)
        ):
            prefix, bounds = b"", None
    return ("num", integer, bounds, phase, prefix)


def _residual(head):
    """Merge bounded integer prefixes with identical allowed suffix intervals."""
    _, _, bounds, phase, prefix = head
    if bounds is None or phase != "digit":
        return head
    low, high = bounds
    if prefix[0] == 45:
        low, high = (
            -high if high is not None else None,
            -low if low is not None else None,
        )
    n = abs(int(prefix))
    scale = 1
    ranges = []
    while high is None or n * scale <= high:
        first = max(0, (low or 0) - n * scale)
        if high is None and first == 0:
            ranges.append(None)
            break
        last = scale - 1 if high is None else min(high - n * scale, scale - 1)
        ranges.append((first, last) if first <= last else ())
        scale *= 10
    return tuple(ranges)


@lru_cache(maxsize=128)
def _number_table(integer, bounds):
    """Lower the same number syntax used by the schema interpreter."""
    initial = ("num", integer, bounds, "start", b"")
    ids = {initial: 0}
    queue = [initial]
    rows = []
    for head in queue:
        check_budget()
        if len(queue) > 512:
            raise CompileLimit("numeric state budget exceeded")
        edges = []
        for byte in b"0123456789+-.eE":
            nxt = _digit(head, byte)
            if nxt is None:
                continue
            key = _residual(nxt)
            if key not in ids:
                ids[key] = len(queue)
                queue.append(nxt)
            edges.append((byte, ids[key]))
        rows.append((_number_complete(head), tuple(edges)))
    return tuple(rows)


def _single_parameter(fields):
    if fields.extra or fields.possible.bit_count() > 1:
        return None
    if not fields.possible:
        return SingleParameter()
    idx = fields.possible.bit_length() - 1
    name = fields.names[idx].encode()
    return _scalar(fields.children[idx], name, bool(fields.required))


def _scalar(rule, name=b"", required=True):
    raw = False
    strings = set()
    constants = set()
    numbers = set()
    for kind, data in rule.entries:
        if isinstance(data, tuple) and data[0] == "constant":
            if kind == "string":
                strings.add(data[1].encode())
            else:
                constants.add(json.dumps(data[1], allow_nan=False).encode())
        elif kind == "string":
            raw = True
        elif kind == "boolean":
            constants.update((b"true", b"false"))
        elif kind == "null":
            constants.add(b"null")
        elif kind in ("number", "integer"):
            numbers.add((kind == "integer", data))
        else:
            return None
    if len(numbers) > 1 or numbers and constants - {b"true", b"false", b"null"}:
        return None
    # An escaped scalar key can need up to twelve byte states per character.
    # Oversized literals use the same rules with demand-driven masks.
    if 12 * len(name) + sum(map(len, strings | constants)) > 8192:
        return None
    return SingleParameter(
        name,
        required,
        raw,
        tuple(sorted(strings)),
        tuple(sorted(constants)),
        _number_table(*numbers.pop()) if numbers else (),
    )


def compile_json_schema(vocab: Vocab, payload: dict, *, host_factory=None):
    """Lower a bounded response, delegating dynamic rules to the host backend."""
    if payload == {"type": "object"}:
        from .json_plan import compile_json_object

        return compile_json_object(vocab)
    rule = _Compiler(payload).build()
    from .schema_response import compile_closed, compile_field

    if len(rule.entries) == 1 and rule.entries[0][0] == "object":
        layout = _single_parameter(rule.entries[0][1])
        if (
            layout is not None
            and 12 * (len(layout.name or b"") + sum(map(len, layout.strings)))
            <= 8192
        ):
            return compile_field(vocab, layout)
    plan = compile_closed(vocab, rule, _scalar)
    if plan is not None or host_factory is None:
        return plan
    return host_factory(vocab, rule)
