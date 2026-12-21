# SPDX-License-Identifier: Apache-2.0
"""Check DSML field continuations against independent schema cursors."""

from dataclasses import replace
from itertools import permutations
from weakref import ref

import numpy as np
import pytest

from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.schema_plan import (
    SchemaProgram,
    _Fields,
    _tool_fields,
    compile_schema,
)

MARK = 257
CLOSE = [*b"</", MARK, *b" invoke>\n</", MARK, *b" calls>"]
OPEN = [*b" calls>\n<", MARK, *b' invoke name="run">\n']


@pytest.fixture(scope="module")
def vocab():
    return Vocab(
        [bytes([i]) for i in range(256)]
        + [b"<eos>", "｜DSML｜".encode(), b"ter>\n</", b'true">a<', b" parameter>\n<"],
        eos_id=256,
        dsml_id=MARK,
    )


def _payload(required):
    schema = {
        "properties": {
            "s": {"type": "string"},
            "s2": {"type": "string"},
            "n": {"type": "integer", "minimum": -10, "maximum": 5},
            "i": {"enum": ["echo", "print", ""]},
        },
        "additionalProperties": False,
        "required": required,
    }
    return {
        "parallel": True,
        "prefilled": False,
        "tools": [
            {"name": "run", "custom": False, "schema": schema},
            {"name": "run2", "custom": False, "schema": None},
        ],
    }


def _cursor(payload, vocab):
    names = tuple(t["name"].encode() + b'">\n' for t in payload["tools"])
    children = tuple(tuple(_tool_fields(t)) for t in payload["tools"])
    dispatch = _Fields(names, children, 0, None)
    return SchemaProgram(vocab, (b" calls>\n", ("calls", dispatch, True)))


def _check(plan, ref, vocab, tokens):
    cursor = ref.session()
    state, stack = plan.initial, 0
    for token in [*tokens, vocab.eos_id]:
        mask = plan.mask(state, stack)
        assert np.array_equal(mask, cursor.mask())
        accepted = cursor.accept_token(token)
        if token == vocab.eos_id:
            return accepted
        state, stack = plan.step(state, stack, token)
        assert (state >= 0) == accepted
        if not accepted:
            return False


def _field(name, value):
    kind = b"false" if name == b"n" else b"true"
    return [
        60,
        MARK,
        *b' parameter name="',
        *name,
        *b'" string="',
        *kind,
        *b'">',
        *value,
        *b"</",
        MARK,
        *b" parameter>\n",
    ]


@pytest.mark.parametrize("required", [[], ["s", "n"], ["s", "s2", "n", "i"]])
def test_unordered_scalars_and_fused_raw_return(vocab, required):
    payload = _payload(required)
    plan = compile_schema(vocab, "deepseek_v41_tools", payload)
    assert isinstance(plan, Plan)
    rescanned = replace(plan)
    assert np.array_equal(plan.forced, rescanned.forced)
    assert plan.loops == rescanned.loops
    assert plan.max_push == rescanned.max_push and plan.max_pop == rescanned.max_pop
    ref = _cursor(payload, vocab)
    fields = [
        _field(b"s", [*b"a</", MARK, *b" param>"]),
        _field(b"s2", "汉字".encode()),
        _field(b"n", b" -1 "),
        _field(b"i", b""),
    ]
    for order in permutations(fields):
        assert _check(plan, ref, vocab, OPEN + sum(order, []) + CLOSE)
    assert not _check(plan, ref, vocab, OPEN + fields[0] * 2 + CLOSE)
    assert not _check(plan, ref, vocab, OPEN + _field(b"n", b"6") + CLOSE)
    prefix = OPEN + [60, MARK, *b' parameter name="s" string="', 259, 47, MARK]
    # A fused closing piece is valid precisely when no required field remains.
    assert _check(plan, ref, vocab, prefix + [*b" parame", 258] + CLOSE[2:]) == (
        not required
    )
    assert _check(
        plan, ref, vocab, prefix + [260] + fields[1][1:] + fields[2] + fields[3] + CLOSE
    )


def test_tool_link_cache_scope_and_live_identity(vocab):
    payload = _payload(["s"])
    first = compile_schema(vocab, "deepseek_v41_tools", payload)
    payload["tools"].reverse()
    assert compile_schema(vocab, "deepseek_v41_tools", payload) is first
    assert compile_schema(vocab, "deepseek_v41_tools", _payload(["n"])) is not first
    payload["parallel"] = False
    assert compile_schema(vocab, "deepseek_v41_tools", payload) is not first
    old = ref(first)
    del first
    assert old() is None


def test_open_and_large_objects_remain_dynamic(vocab):
    for extra, count in ((True, 2), (False, 65)):
        payload = _payload([])
        schema = payload["tools"][0]["schema"]
        schema["additionalProperties"] = extra
        schema["properties"] = {str(i): {"type": "string"} for i in range(count)}
        assert isinstance(compile_schema(vocab, "deepseek_v41_tools", payload), SchemaProgram)


@pytest.mark.parametrize("count", [6, 8, 16])
def test_wide_closed_tool_compiles_to_bitmap_plan(vocab, count):
    payload = _payload([])
    schema = payload["tools"][0]["schema"]
    schema["additionalProperties"] = False
    schema["properties"] = {
        f"p{i}": ({"type": "string"} if i % 2 == 0 else {"type": "integer"})
        for i in range(count)
    }
    schema["required"] = ["p0", f"p{count - 1}"]
    plan = compile_schema(vocab, "deepseek_v41_tools", payload)
    assert isinstance(plan, Plan)
    assert plan.bitmap is not None
    ref = _cursor(payload, vocab)
    # Test valid subset, full reordered set, missing required, and duplicate key.
    subset = [
        [60, MARK, *f' parameter name="p{count - 1}" string="false">42</'.encode(), MARK, *b" parameter>\n"],
        [60, MARK, *b' parameter name="p0" string="true">hi</', MARK, *b" parameter>\n"],
    ]
    assert _check(plan, ref, vocab, OPEN + sum(subset, []) + CLOSE)
    assert not _check(plan, ref, vocab, OPEN + subset[0] + CLOSE)
    assert not _check(plan, ref, vocab, OPEN + subset[0] + subset[0] + subset[1] + CLOSE)


@pytest.mark.parametrize("count", [39, 67, 128, 256])
def test_shared_parameter_tails_keep_distinct_layouts(vocab, count):
    """Declaration order must not change follower tables or leak sibling keys."""
    from vllm.keel.models.deepseek_v41.schema_tools import compile_graph
    from vllm.keel.runtime.grammar_codec import _decode_plan, _encode_plan

    tools = [
        dict(
            name=f"t{i:03}",
            custom=False,
            schema={
                "properties": {
                    f"k{i % 128}": {"type": ["string", "null"]},
                    "n": {"type": "array", "items": {"enum": [1, 12, False]}},
                },
                "required": ["n"],
                "additionalProperties": False,
            },
        )
        for i in range(count)
    ]
    payload = dict(tools=tools, parallel=True, prefilled=False)
    plan = compile_schema(vocab, "deepseek_v41_tools", payload)
    assert isinstance(plan, Plan)
    record = _encode_plan(plan)
    follower = compile_graph(vocab, dict(payload, tools=tools[::-1]), plan_only=True)
    assert _encode_plan(follower) == record
    restored = _decode_plan(vocab, record)
    ref = _cursor(payload, vocab)
    prefix = [*b" calls>\n<", MARK, *b' invoke name="t000">\n']
    required = _field(b"n", b"[1,12,false]")
    field = _field(b"k0", "树".encode())
    assert _check(restored, ref, vocab, prefix + field + required + CLOSE)
    assert not _check(restored, ref, vocab, prefix + field + CLOSE)
    assert not _check(restored, ref, vocab, prefix + required + required + CLOSE)
    assert not _check(restored, ref, vocab, prefix + _field(b"k1", b"x"))


def test_open_argument_overlay_preserves_explicit_keys(vocab):
    payload = _payload(["n"])
    payload["tools"][0]["schema"]["properties"] = {
        "n": {
            "properties": {"a": {"const": 1}, "ab": False},
            "additionalProperties": {"type": "string"},
        }
    }
    plan = compile_schema(vocab, "deepseek_v41_tools", payload)
    assert isinstance(plan, Plan)
    ref = _cursor(payload, vocab)
    for data, expected in (
        (rb'{"\u0061":1,"abc":"ok"}', True),
        (b'{"a":"wrong"}', False),
        (b'{"ab":"wrong"}', False),
        (rb'{"a":1,"\u0061":1}', False),
    ):
        assert _check(plan, ref, vocab, OPEN + _field(b"n", data) + CLOSE) == expected
