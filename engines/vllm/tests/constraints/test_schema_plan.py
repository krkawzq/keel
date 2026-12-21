# SPDX-License-Identifier: Apache-2.0
"""Verify incremental schema semantics across ordinary and native DSML symbols."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.schema_plan import (
    _WS,
    SchemaProgram,
    _Compiler,
    compile_schema,
)

EOS = 256
DSML = 257
CONTROL = "｜DSML｜".encode()
MERGES = [
    b'">{',
    b"}</",
    b'"></',
    b'":',
    b' \t {"x":',
    b"false}",
    b"ter>\n</",
    b'":true}',
    b"\xed\xa0",
    b"\xf0\x90",
    b" abc\n",
    b"\\u",
    b'n"/>',
]


@pytest.fixture(scope="module")
def vocab():
    return Vocab(
        [bytes([i]) for i in range(256)]
        + [b"<eos>", CONTROL, b"<think>", b"</think>", b"<pad>"]
        + MERGES,
        eos_id=EOS,
        dsml_id=DSML,
        think_start_id=258,
        think_end_id=259,
        default_banned_ids=[258, 260],
    )


def tools(schema=None, *, parallel=True, prefilled=False):
    return {
        "tools": [
            {"name": "run", "custom": False, "schema": schema},
            {"name": "run2", "custom": True, "schema": None},
        ],
        "parallel": parallel,
        "prefilled": prefilled,
    }


def call(parameters, name="run", start=True):
    tokens = list(b" calls>\n") if start else []
    tokens.extend([60, DSML, *f' invoke name="{name}">\n'.encode()])
    for key, value, raw in parameters:
        tokens.extend([60, DSML, *f' parameter name="{key}" string="'.encode()])
        tokens.extend(b'true">' if raw else b'false">')
        tokens.extend(value)
        tokens.extend([*b"</", DSML, *b" parameter>\n"])
    return tokens + [*b"</", DSML, *b" invoke>\n"]


CLOSE = [*b"</", DSML, *b" calls>"]


def allowed(mask, token):
    return bool((int(mask[token // 32]) >> (token % 32)) & 1)


def accepts(program, tokens):
    if isinstance(program, Plan):
        state, stack = program.initial, 0
        for t in tokens:
            mask = program.mask(state, stack)
            state, stack = program.step(state, stack, t)
            assert (state >= 0) == allowed(mask, t)
            if state < 0:
                return False
        return allowed(program.mask(state, stack), EOS)
    m = program.session()
    for t in [*tokens, EOS]:
        valid = allowed(m.mask(), t)
        assert m.accept_token(t) == valid
        if not valid:
            return False
    return m.is_terminated()


def test_tools_and_custom(vocab):
    prog = compile_schema(vocab, "deepseek_v41_tools", tools())
    assert isinstance(prog, Plan)
    quoted = [*b"</", *CONTROL, *b" parameter>\n</", DSML, *b" calls>", 259]
    data = [("π", quoted, True), ("arg", b'{"n":[false,{},null]}', False)]
    custom = call([("input", b"", True)], "run2", False)
    assert accepts(prog, call(data) + custom + CLOSE)
    assert accepts(prog, call([]) + CLOSE)
    assert not accepts(prog, call([], name="other") + CLOSE)
    assert not accepts(prog, call([], name="run2") + CLOSE)
    for key, value, raw in [("x", b"abc", True), ("input", b"null", False)]:
        assert not accepts(prog, call([(key, value, raw)], "run2") + CLOSE)
    for value in (b"\xff", b"\xc0\x80", b"\xf4\x90\x80\x80", b"\xed\xa0", b"\xf0"):
        assert not accepts(prog, call([("x", value, True)]) + CLOSE)
    assert not accepts(prog, call([("", b"abc", True)]) + CLOSE)


def test_cross_boundary_pieces(vocab):
    prog = compile_schema(vocab, "deepseek_v41_tools", tools(parallel=False, prefilled=True))
    tid = vocab.decoded_tokens.index
    data = [
        60,
        DSML,
        *b' invoke name="run">\n\n<',
        DSML,
        *b' parameter name="x" string="false',
        tid(b'">{'),
        *b'"k":[1,2]',
        tid(b"}</"),
        DSML,
        *b" parameter>\n<",
        DSML,
        *b' parameter name="y" string="true',
        tid(b'"></'),
        DSML,
        *b" parame",
        tid(b"ter>\n</"),
        DSML,
        *b" invoke>\n",
    ]
    assert accepts(prog, data + CLOSE)
    assert not accepts(prog, data + data + CLOSE)
    assert not accepts(prog, data + CLOSE[:-1])
    assert not accepts(prog, data + CLOSE + [32])
    for bad in (b"[]{}", b'{"a":}', b"[0,]", b"01"):
        assert not accepts(prog, call([("x", bad, False)], start=False) + CLOSE)


def test_unordered_typed_tool_arguments(vocab):
    keys = {
        f"x{i}": {"type": "integer", "minimum": -2, "maximum": 8} for i in range(12)
    }
    keys["cmd"] = {"enum": ["echo", "print"]}
    schema = {"properties": keys, "required": list(keys), "additionalProperties": False}
    prog = compile_schema(vocab, "deepseek_v41_tools", tools(schema))
    args = [("cmd", b"print", True)] + [
        (f"x{i}", b"-1", False) for i in reversed(range(12))
    ]
    assert accepts(prog, call(args) + CLOSE)
    assert accepts(prog, call(args[::-1]) + CLOSE)
    assert not accepts(prog, call(args[1:]) + CLOSE)
    assert not accepts(prog, call(args + [args[0]]) + CLOSE)
    for bad in (("cmd", b"ls", True), ("cmd", b'"print"', False), ("x0", b"9", False)):
        assert not accepts(prog, call([bad] + args[1:]) + CLOSE)


def test_schema_recursion_and_key_escapes(vocab):
    schema = {
        "type": "object",
        "properties": {
            "😀": {"type": "integer", "minimum": 23, "exclusiveMaximum": 26},
            "row": {
                "type": "array",
                "items": {"$ref": "#"},
                "minItems": 1,
                "maxItems": 2,
            },
        },
        "required": ["😀"],
        "additionalProperties": False,
    }
    prog = compile_schema(vocab, "json_schema", schema)
    obj = {"😀": 24, "row": [{"😀": 23}, {"😀": 25}]}
    for ascii in (True, False):
        assert accepts(prog, json.dumps(obj, ensure_ascii=ascii).encode())
    for bad in (b'{"row":[]}', b'{"\\uD83D\\uDE00":26}', b"{}", b'{"x":1}'):
        assert not accepts(prog, bad)
    m = prog.session()
    assert all(m.accept_token(t) for t in b'{"')
    for invalid in [b"x", b"\xf1", b"\\uD82", b"\\uD83D\\uDD"]:
        branch = m.fork()
        assert not all(branch.accept_token(t) for t in invalid)
    assert all(m.accept_token(t) for t in b'\\uD83D\\uDE00":25}')
    assert allowed(m.mask(), EOS)


def test_response_schema_variants(vocab):
    prog = compile_schema(
        vocab,
        "json_schema",
        {
            "type": "array",
            "prefixItems": [{"type": "string"}, {"const": {"a": True, "b": 42}}],
            "items": {"anyOf": [{"type": "null"}, {"enum": [1, 2]}]},
            "minItems": 2,
            "maxItems": 4,
        },
    )
    assert accepts(prog, b'["\\uD83C\\uDF75",{"b":42,"a":true},1,null]')
    for bad in (b'["\\ud800"]', b'["x",{}]', b'["x",{"b":42,"a":true},false]'):
        assert not accepts(prog, bad)


def test_declared_key_cannot_fall_through_to_additional(vocab):
    prog = compile_schema(
        vocab,
        "json_schema",
        {
            "properties": {"x": {"type": "integer"}},
            "additionalProperties": {"type": "boolean"},
        },
    )
    assert accepts(prog, b'{"a":true,"x":3}')
    for bad in (b'{"x":false}', b'{"\\u0078":false}', b'{"x":3,"x":2}'):
        assert not accepts(prog, bad)


def test_dynamic_masks_equal_independent_forks(vocab):
    schema = {
        "properties": {
            "x": {"type": "boolean"},
            "y": {"type": "integer"},
            "z": {"type": "array", "maxItems": 2},
        },
        "additionalProperties": False,
    }
    prog = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(schema).build(), False), _WS), response=True
    )
    m = prog.session()
    for t in b' \n {"x":true}':
        independent = [m.fork().accept_token(k) for k in range(vocab.vocab_size)]
        mask = np.unpackbits(m.mask().view(np.uint8), bitorder="little")
        assert np.array_equal(mask[: vocab.vocab_size], independent)
        assert m.accept_token(t)
    assert m.accept_token(EOS)
    assert m.is_terminated()


@pytest.mark.parametrize(
    "invalid",
    [
        {"$ref": "#"},
        {"type": "array", "minItems": 3, "maxItems": 2},
        {"anyOf": []},
        {"enum": []},
        {"type": "integer", "minimum": 5, "maximum": 4},
        {"oneOf": [{"type": "number"}, {"type": "integer"}]},
        {"type": "string", "pattern": "[a-z]"},
        {"required": ["x"], "additionalProperties": False},
    ],
)
def test_reject_unsupported_or_empty(vocab, invalid):
    with pytest.raises(ValueError):
        compile_schema(vocab, "json_schema", invalid)


@pytest.mark.parametrize(
    "field,value,string",
    [
        ({"type": "string"}, b"abc</foo", True),
        ({"type": "boolean"}, b"\nfalse \t", False),
        ({"enum": [1, 12, 0, False, None]}, b" 12", False),
        ({"enum": ["", "a", "aa"]}, b"", True),
    ],
)
def test_specialized_tool_dispatch(vocab, field, value, string):
    schema = {
        "properties": {"x": field},
        "required": ["x"],
        "additionalProperties": False,
    }
    req = tools(schema)
    req["tools"].extend(
        [
            {"name": "same", "custom": False, "schema": schema},
            {
                "name": "zero",
                "custom": False,
                "schema": {"additionalProperties": False},
            },
            {"name": "maybe", "custom": False, "schema": dict(schema, required=[])},
            {"name": "free", "custom": False, "schema": None},
        ]
    )
    prog = compile_schema(vocab, "deepseek_v41_tools", req)
    assert isinstance(prog, Plan)
    args = [("x", value, string)]
    assert accepts(prog, call(args) + call(args, "same", False) + CLOSE)
    assert accepts(prog, call([], "maybe") + CLOSE)
    assert accepts(prog, call(args, "maybe") + CLOSE)
    assert accepts(prog, call([], "zero") + CLOSE)
    assert accepts(prog, call([("n", b'{"a":[1,2]}', False)], "free") + CLOSE)
    assert not accepts(prog, call(args, "zero") + CLOSE)
    assert not accepts(prog, call([]) + CLOSE)
    assert not accepts(prog, call(args + args) + CLOSE)
    assert not accepts(prog, call([("other", value, string)]) + CLOSE)


def test_unproductive_recursive_edges(vocab):
    cycle = {
        "type": "object",
        "properties": {"next": {"$ref": "#"}},
        "required": ["next"],
    }
    with pytest.raises(ValueError):
        compile_schema(vocab, "json_schema", cycle)
    optional = {
        "properties": {
            "x": {**cycle, "properties": {"next": {"$ref": "#/properties/x"}}}
        },
        "additionalProperties": False,
    }
    prog = compile_schema(vocab, "json_schema", optional)
    assert accepts(prog, b"{}")
    assert not accepts(prog, b'{"x":{}}')


def test_numeric_boundaries_never_resume_digits_after_space(vocab):
    for field, valid in (
        ({"enum": [1, 12]}, b"12"),
        ({"type": "number"}, b"1.25e-9"),
        ({"type": "integer"}, b"-20"),
    ):
        schema = {
            "properties": {"x": field},
            "required": ["x"],
            "additionalProperties": False,
        }
        prog = compile_schema(vocab, "deepseek_v41_tools", tools(schema))
        assert isinstance(prog, Plan)
        assert accepts(prog, call([("x", b"\t " + valid + b"\n", False)]) + CLOSE)
        for bad in (b"1 2", b"-.3", b"1e-", b"1 e3", b"01", b"  "):
            assert not accepts(prog, call([("x", bad, False)]) + CLOSE)


def test_response_terminates_on_object_boundary(vocab):
    from vllm.keel.runtime.grammar import GrammarSession

    schema = {"properties": {"x": {"type": "string"}}}
    program = compile_schema(vocab, "json_schema", schema)
    m = GrammarSession(program, vocab)
    assert all(m.accept_token(t) for t in b'{"x":"')
    mask = m._next_mask().numpy()[0]
    for reserved in (DSML, 258, 259):
        assert not allowed(mask, reserved)
        assert not m.accept_token(reserved)
    assert all(m.accept_token(t) for t in b'"}')
    assert np.flatnonzero(
        np.unpackbits(m._next_mask().numpy()[0].view(np.uint8), bitorder="little")
    ).tolist() == [EOS]


def test_single_string_plan_matches_explicit_object_schema(vocab):
    keys = ("value", "😀π", 'a/\n"', "")
    for name in keys:
        props = {name: {"type": "string"}}
        schema = {
            "properties": props,
            "required": [name],
            "additionalProperties": False,
        }
        prog = compile_schema(vocab, "json_schema", schema)
        assert isinstance(prog, Plan)
        for escaped in (False, True):
            key = json.dumps(name, ensure_ascii=escaped).replace("/", r"\/")
            value = json.dumps('😀π\\\n\t"', ensure_ascii=escaped)
            assert accepts(prog, f" \n{{\t{key}  : {value} \r}}".encode())
        assert not accepts(prog, b"{}")
        assert not accepts(prog, b'{"other":""}')
        assert not accepts(prog, b'{"value":"\\udc00"}')
        optional = compile_schema(vocab, "json_schema", {**schema, "required": []})
        assert accepts(optional, b"{\n }")


def test_string_plan_bpe_can_cross_key_and_value_boundary(vocab):
    v = Vocab(
        [*vocab.decoded_tokens, b' {"va', b'lue" : "abc', b'"} \n', b'"}\n{'],
        eos_id=EOS,
        dsml_id=DSML,
        think_start_id=258,
        think_end_id=259,
        default_banned_ids=[258, 260],
    )
    schema = {
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
        "additionalProperties": False,
    }
    prog = compile_schema(v, "json_schema", schema)
    start = vocab.vocab_size
    assert accepts(prog, [start, start + 1, start + 2])
    assert not accepts(prog, [start, start + 1, start + 3])
    assert accepts(prog, rb'{"\u0076a\u006Cue":"\uD800\uDC00"}')
    assert not accepts(prog, rb'{"value":"a","value":"b"}')


@pytest.mark.parametrize(
    "field,accepted,rejected",
    [
        (
            {"type": "integer", "minimum": -145, "exclusiveMaximum": 46},
            [b"0", b"-0", b"-145", b"45"],
            [b"46", b"-146", b"0.1"],
        ),
        (
            {"type": "integer", "minimum": 98765},
            [b"98765", b"100000", b"1234567890"],
            [b"98764", b"-1"],
        ),
        ({"type": "number"}, [b"1e-18", b"0.12", b"-4"], [b"01", b".4", b"+4"]),
        (
            {"anyOf": [{"type": "integer"}, {"type": "number"}, {"const": None}]},
            [b"null", b"1.5e-2", b"-2"],
            [b"01", b"false", b"3."],
        ),
        (
            {"enum": [None, True, 1, "ok"]},
            [b"null", b"true", b"1", b'"ok"'],
            [b"false", b"2", b'"x"'],
        ),
        ({"type": ["string", "boolean"]}, [b"true", b'"a\\u003cb"'], [b"null", b"1"]),
    ],
)
def test_single_scalar_plans(vocab, field, accepted, rejected):
    schema = {
        "properties": {"x": field},
        "additionalProperties": False,
        "required": ["x"],
    }
    json_plan = compile_schema(vocab, "json_schema", schema)
    tool_plan = compile_schema(vocab, "deepseek_v41_tools", tools(schema))
    assert isinstance(json_plan, Plan) and isinstance(tool_plan, Plan)
    for value in accepted + rejected:
        expected = value in accepted
        assert accepts(json_plan, b' { "x" : ' + value + b"\t}") == expected
        if not value.startswith(b'"'):
            assert accepts(tool_plan, call([("x", value, False)]) + CLOSE) == expected


def test_long_unicode_key_and_shared_prefixes(vocab):
    key = "前缀" * 120
    schema = {
        "properties": {key: {"type": "boolean"}},
        "required": [key],
        "additionalProperties": False,
    }
    prog = compile_schema(vocab, "json_schema", schema)
    assert accepts(prog, json.dumps({key: True}, ensure_ascii=False).encode())
    assert not accepts(prog, json.dumps({key[:-1]: True}, ensure_ascii=False).encode())


def test_mixed_tool_set_keeps_per_name_obligations(vocab):
    schema = {
        "properties": {"a": {"type": "integer"}, "ab": {"type": "string"}},
        "required": ["a"],
        "additionalProperties": False,
    }
    request = tools(schema)
    request["tools"].append({"name": "run20", "custom": False, "schema": None})
    prog = compile_schema(vocab, "deepseek_v41_tools", request)
    strict = call([("a", b"2", False)])
    free = call([("unknown", b'"x"', False)], "run20", False)
    custom = call([("input", b"abc", True)], "run2", False)
    assert accepts(prog, strict + custom + free + CLOSE)
    assert not accepts(prog, strict + call([], "run", False) + CLOSE)
    assert not accepts(prog, strict + call([], "run2", False) + CLOSE)
    assert not accepts(prog, strict + call([], "run200", False) + CLOSE)


def test_nested_closed_objects_and_unbounded_arrays(vocab):
    def closed(**fields):
        return {
            "type": "object",
            "properties": fields,
            "additionalProperties": False,
            "required": list(fields),
        }

    text = {"type": "string"}
    item = closed(n={"type": "integer"}, label=text)
    schema = closed(value=text, meta={"type": "array", "items": item})
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan)
    for data in (
        {"meta": [], "value": ""},
        {"value": "🎲", "meta": [{"n": -3, "label": "树"}, {"label": "x", "n": 0}]},
        {"meta": [{"label": '"\n', "n": 1}] * 50, "value": "a"},
    ):
        assert accepts(plan, json.dumps(data).encode())
    for bad in (
        b'{"value":1,"meta":[]}',
        b'{"value":"","meta":[{}]}',
        b'{"value":"","meta":[{"n":1,"label":2}]}',
        b'{"meta":[],"meta":[],"value":"foo"}',
        b'{"value":"","meta":[{"n":1,"label":"a"},]}',
        b'{"value":"","meta":[{"n":1,"label":"a","x":2}]}',
    ):
        assert not accepts(plan, bad)


def test_optional_closed_fields_preserve_permutations(vocab):
    props = {
        "key": {"type": "boolean"},
        "key2": {"type": "integer", "minimum": 10, "maximum": 19},
        "key20": {"type": "string", "enum": ["a", "aa", "ab", "abc"]},
    }
    plan = compile_schema(
        vocab,
        "json_schema",
        {"properties": props, "additionalProperties": False, "required": ["key20"]},
    )
    assert isinstance(plan, Plan)
    assert accepts(plan, b'{"key20":"a"}')
    assert accepts(plan, b'{"key":true,"key20":"abc","key2":16}')
    assert accepts(plan, b'{"key20":"aa","key2":10,"key":false}')
    assert not accepts(plan, b'{"key2":16}')
    assert not accepts(plan, b'{"key20":"aa","key2":20}')
    assert not accepts(plan, b'{"key20":"ab","key20":"abc"}')


def test_nested_table_and_lazy_masks_agree_at_every_boundary(vocab):
    schema = {
        "properties": {
            "value": {"type": "string"},
            "meta": {
                "type": "array",
                "items": {
                    "properties": {
                        "label": {"type": "string"},
                        "n": {"type": "integer"},
                    },
                    "required": ["label", "n"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["value", "meta"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    program = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(schema).build(), False), _WS), response=True
    )
    for data in (
        b'{"meta":[{"n":-2,"label":"\\uD83D\\uDE00"},{"label":"x","n":0}],"value":""}',
        ' {"value": "tree树", "meta":[]}'.encode(),
    ):
        state, stack = plan.initial, 0
        matcher = program.session()
        for token in [*data, EOS]:
            mask = plan.mask(state, stack)
            assert np.array_equal(mask, matcher.mask())
            assert matcher.accept_token(token)
            state, stack = plan.step(state, stack, token)
        assert state == -1 and matcher.is_terminated()


@pytest.mark.parametrize("choice", ["oneOf", "anyOf"])
@pytest.mark.parametrize("reverse", [True, False])
def test_reject_non_consuming_schema_cycle(vocab, choice, reverse):
    variants = [{"const": 1}, {"$ref": "#/properties/v"}]
    if reverse:
        variants.reverse()
    with pytest.raises(ValueError):
        compile_schema(vocab, "json_schema", {"properties": {"v": {choice: variants}}})


def test_recursion_through_unions(vocab):
    schema = {
        "$defs": {
            "a": {"anyOf": [{"$ref": "#/$defs/b"}]},
            "b": {"anyOf": [{"const": 1}, {"$ref": "#/$defs/a"}]},
        },
        "properties": {"v": {"$ref": "#/$defs/a"}},
    }
    with pytest.raises(ValueError, match="cyclic"):
        compile_schema(vocab, "json_schema", schema)
    for branch in [
        {"type": "array", "items": {"anyOf": [{"$ref": "#"}, {"const": 1}]}},
        {"type": "object", "properties": {"v": {"anyOf": [{"$ref": "#"}]}}},
    ]:
        for variants in [[branch, {"type": "null"}], [{"type": "null"}, branch]]:
            program = compile_schema(vocab, "json_schema", {"anyOf": variants})
            data = b'{"v":{"v":null}}' if branch["type"] == "object" else b"[[null],1]"
            assert accepts(program, data)


@pytest.mark.parametrize(
    "invalid",
    [
        {"type": "integer", "const": 1.5},
        {"type": "integer", "enum": [True, 0, 1], "minimum": 4},
        {"type": "integer", "enum": [1], "exclusiveMaximum": 1},
        {"type": "integer", "anyOf": [{"const": 1.5}]},
        {"const": "c", "enum": ["a", "b"]},
        {"const": True, "enum": [1]},
        {"const": 9007199254740993, "enum": [9007199254740992]},
    ],
)
def test_empty_intersection_in_optional_fields(vocab, invalid):
    with pytest.raises(ValueError):
        compile_schema(vocab, "json_schema", {"properties": {"optional": invalid}})


def test_integer_constants_and_exact_intersection(vocab):
    program = compile_schema(
        vocab,
        "json_schema",
        {"type": "integer", "const": 1.0, "enum": [1, 2], "minimum": 1.0},
    )
    assert accepts(program, b"1")
    assert not accepts(program, b"2")
    assert not accepts(program, b"true")
    program = compile_schema(
        vocab,
        "json_schema",
        {"const": [0.5, 1.0, {"k": 2.0}], "enum": [[0.50, 1, {"k": 2}]]},
    )
    assert accepts(program, b'[0.5,1,{"k":2}]')


@pytest.mark.parametrize("name", ['a" b', 'a"\t', 'a"\u3000b', "x::y::z", "a\rb", " "])
def test_ambiguous_dsml_tool_names(vocab, name):
    declarations = tools()
    declarations["tools"][0]["name"] = name
    with pytest.raises(ValueError):
        compile_schema(vocab, "deepseek_v41_tools", declarations)


def test_unicode_string_constants_match_escaped_scalars(vocab):
    field = {"enum": ["", "a", "aa", "a\n", "a/🌏树"]}
    for properties in [
        {"x": field},
        {"x": field, "y": {"type": "integer"}},
        {"x": field, "a": False, "b": False, "c": False},
    ]:
        schema = {
            "properties": properties,
            "required": ["x"],
            "additionalProperties": False,
        }
        program = compile_schema(vocab, "json_schema", schema)
        for value in field["enum"]:
            for ascii in True, False:
                assert accepts(
                    program, json.dumps({"x": value}, ensure_ascii=ascii).encode()
                )
        assert accepts(program, rb'{"x":"\u0061\/\uD83c\udF0f\u6811"}')
        for bad in [
            rb'{"x":"\u0062"}',
            rb'{"x":"a/\uD83C\uDF0E\u6811"}',
            b'{"x":"aaa"}',
        ]:
            assert not accepts(program, bad)


def test_depth_limited_recursive_values(vocab):
    schema = {"type": "array", "items": {"$ref": "#"}}
    program = compile_schema(vocab, "json_schema", schema)
    assert accepts(program, b"[" * 255 + b"]" * 255)
    assert not accepts(program, b"[" * 256 + b"]" * 256)
    optional = {
        "properties": {"v": {"$ref": "#"}, "k": {"type": "null"}},
        "additionalProperties": False,
    }
    program = compile_schema(vocab, "json_schema", optional)
    prefix = b'{"v":' * 254
    assert accepts(program, prefix + b'{"k":null}' + b"}" * 254)
    assert not accepts(program, prefix + b'{"v":{}}' + b"}" * 254)
    # At maximum nesting, a key requiring two more containers cannot be
    # emitted even partially. A different property can still finish.
    nested = {"type": "array", "minItems": 1, "items": {"type": "array"}}
    optional["properties"]["v"] = {"anyOf": [{"$ref": "#"}, nested]}
    program = compile_schema(vocab, "json_schema", optional)
    assert accepts(program, prefix + b'{"k":null}' + b"}" * 254)
    assert not accepts(program, prefix + b"[[]]" + b"}" * 254)


def test_dsml_parameters_have_independent_depth_budgets(vocab):
    schema = {"properties": {"x": True, "y": True}, "required": ["x", "y"]}
    program = compile_schema(vocab, "deepseek_v41_tools", tools(schema))
    value = b"[" * 255 + b"1" + b"]" * 255
    assert accepts(program, call([("x", value, False), ("y", value, False)]) + CLOSE)
    assert not accepts(
        program, call([("x", b"[" + value + b"]", False), ("y", value, False)]) + CLOSE
    )


def test_bound_union_expansion_across_repeated_references(vocab):
    schema = {
        "$defs": {"choices": {"enum": list(range(64))}},
        "properties": {"v": {"anyOf": [{"$ref": "#/$defs/choices"}] * 65}},
    }
    with pytest.raises(ValueError, match="expansion"):
        compile_schema(vocab, "json_schema", schema)


def test_dynamic_text_fast_path_matches_cursor_and_rollback(vocab):
    from vllm.keel.runtime.grammar import GrammarSession

    fields = {key: {"type": "string"} for key in "abcdefg"}
    rule = {"type": "object", "properties": fields, "additionalProperties": True}
    raw = call([("a", b"@", True)])
    split = raw.index(ord("@"))
    json_prog = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(rule).build(), False), _WS), response=True
    )
    dsml_prog = compile_schema(vocab, "deepseek_v41_tools", tools(rule))
    assert isinstance(dsml_prog, SchemaProgram)
    for program, prefix, tail in (
        (json_prog, list(b'{"a":"'), list(b'"}')),
        (
            dsml_prog,
            raw[:split],
            raw[split + 1 :] + CLOSE,
        ),
    ):
        session = GrammarSession(program, vocab)
        assert session.accept_tokens(prefix) == len(prefix)
        anchor = session._matcher.state
        assert session._loop is not None
        for token in range(vocab.vocab_size):
            reference = session._matcher.fork()
            expected = reference.accept_token(token)
            fork = session.fork()
            assert fork.accept_token(token) == expected
            if expected:
                assert fork._matcher.state == reference.state
        assert session.accept_tokens(b"tag") == 3
        assert session._matcher.state == anchor
        session.rollback(2)
        assert session._matcher.state == anchor
        assert session.accept_tokens(tail) == len(tail)
        assert session.accept_token(EOS)


@pytest.mark.parametrize("count", [5, 6, 8, 16, 32])
def test_wide_object_masks_match_cursor_during_reordered_fields(vocab, count):
    base_names = ["value", "count", "ok", "tag", "large", "active"]
    base_types = ("string", "integer", "boolean", "string", "boolean", "boolean")
    names = base_names[:count] + [f"f{i}" for i in range(max(0, count - len(base_names)))]
    types = [base_types[i % len(base_types)] for i in range(count)]
    props = {name: {"type": t} for name, t in zip(names, types)}
    schema = {
        "type": "object",
        "properties": props,
        "required": ["value", "ok"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan)
    host = SchemaProgram(
        vocab, (_WS, ("value", _Compiler(schema).build(), False), _WS), response=True
    )
    sample_vals = ["𝄞", -7, True, "¿", False, True]
    full_obj = {
        name: sample_vals[i % len(sample_vals)] for i, name in enumerate(names)
    }
    for values in (
        {"ok": False, "value": "a\\b"},
        dict(reversed(list(full_obj.items()))),
    ):
        data = json.dumps(values, ensure_ascii=False).encode()
        for text in (data, data.replace(b"value", b"val\\u0075e")):
            state, stack = plan.initial, 0
            cursor = host.session()
            for token in [*text, EOS]:
                assert np.array_equal(plan.mask(state, stack), cursor.mask())
                assert cursor.accept_token(token)
                state, stack = plan.step(state, stack, token)
            assert cursor.is_terminated()
    assert not accepts(plan, b'{"ok":true,"value":"a","ok":false}')
    assert not accepts(plan, b'{"ok":true}')


@pytest.mark.parametrize("use_native", [True, False])
def test_array_bitmap_slices_match_replayed_cursor(vocab, use_native):
    """Item resets preserve high parent bits, escaped prefixes and fused closes."""
    from vllm.keel.runtime.grammar_codec import _decode_plan, _encode_plan

    item = {
        "properties": {
            "x": {"enum": [True, False, 1, 12]},
            "x/树": {"oneOf": [{"type": "string"}, {"type": "null"}]},
        },
        "required": ["x"],
        "additionalProperties": False,
    }
    array = {"type": "array", "items": item, "maxItems": 17}
    schema = {
        "properties": {f"p{i}": array for i in range(62)},
        "required": ["p0"],
        "additionalProperties": False,
    }
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan)
    assert plan.bitmap_bits == 64
    restored = _decode_plan(vocab, _encode_plan(plan))
    ref = SchemaProgram(
        vocab,
        (_WS, ("value", _Compiler(schema).build(), False), _WS),
        response=True,
        use_native=use_native,
    )
    fused = vocab.decoded_tokens.index(b'":true}')
    for data, valid in (
        (
            [
                *rb'{"p61":[],"p0":[{"x\/\u6811":"',
                *"🙂".encode(),
                *b'","x',
                fused,
                *b',{"x":12}]}',
            ],
            True,
        ),
        (rb'{"p0":[{"x":1,"\u0078":', False),
        (b'{"p0":[' + b'{"x":1},' * 17, False),
        (b'{"p0":[{"x":false}],"p0"', False),
    ):
        cursor = ref.session()
        state, stack = restored.initial, 0
        for token in [*data, EOS]:
            mask = restored.mask(state, stack)
            np.testing.assert_array_equal(mask, cursor.mask())
            ok = cursor.accept_token(token)
            assert allowed(mask, token) == ok
            if not ok:
                break
            if token != EOS:
                state, stack = restored.step(state, stack, token)
                assert state >= 0
        assert cursor.is_terminated() == valid


@pytest.mark.parametrize(
    "item,values",
    [
        ({"type": ["string", "null"]}, [None, "a\\b", "🎲"]),
        ({"anyOf": [{"type": "number"}, {"type": "integer"}]}, [-3, 0.25]),
        ({"enum": [True, False, "a", "aa", 1, 12, None]}, ["aa", 12, True, None]),
        ({"const": 1}, [1, 1]),
        ({"type": "null"}, [None]),
    ],
)
def test_bounded_scalar_array_prefixes(vocab, item, values):
    schema = {"type": "array", "items": item, "minItems": 1, "maxItems": 32}
    plan = compile_schema(vocab, "json_schema", schema)
    assert isinstance(plan, Plan)
    ref = SchemaProgram(
        vocab,
        (_WS, ("value", _Compiler(schema).build(), False), _WS),
        response=True,
        use_native=False,
    ).session()
    state, stack = plan.initial, 0
    for token in [*json.dumps(values, ensure_ascii=False).encode(), EOS]:
        np.testing.assert_array_equal(plan.mask(state, stack), ref.mask())
        assert ref.accept_token(token)
        state, stack = plan.step(state, stack, token)
    assert not accepts(plan, b"[]")


@pytest.mark.parametrize("count", [512, 1024])
def test_dsml_tool_count_ceiling_device_and_host_codec(vocab, count):
    """Device compiler and host codec admit up to 1,024 tools and match the last tool."""
    import time

    from vllm.keel.models.deepseek_v41.schema_codec import export_schema, import_schema
    from vllm.keel.models.deepseek_v41.schema_tools import compile_graph
    from vllm.keel.runtime.compile_budget import CompileLimit, compile_budget

    # Device plan path for non-strict tools.
    device_tools = [
        {"name": f"t_{i:04d}", "custom": False, "schema": None} for i in range(count)
    ]
    with compile_budget(time.monotonic() + 10.0):
        plan = compile_graph(
            vocab,
            {"tools": device_tools, "parallel": True, "prefilled": False},
            plan_only=False,
        )
    assert isinstance(plan, Plan)

    # Host-matcher codec round-trip (triggered via one recursive strict tool).
    host_tools = [
        {"name": f"h_{i:04d}", "custom": False, "schema": None} for i in range(count)
    ]
    host_tools[0]["schema"] = {
        "type": "object",
        "$defs": {
            "node": {"type": "object", "properties": {"next": {"$ref": "#/$defs/node"}}}
        },
        "properties": {"root": {"$ref": "#/$defs/node"}},
    }
    with compile_budget(time.monotonic() + 10.0):
        host_path = compile_graph(
            vocab,
            {"tools": host_tools, "parallel": True, "prefilled": False},
            plan_only=False,
        )
    assert isinstance(host_path, tuple)
    prog = SchemaProgram(vocab, host_path, response=False, use_native=False)
    encoded = export_schema(prog)
    restored = import_schema(vocab, encoded)

    last_name = f"h_{count - 1:04d}".encode()
    sample = [
        *b" calls>\n<",
        DSML,
        *b' invoke name="',
        *last_name,
        *b'">\n</',
        DSML,
        *b" invoke>\n</",
        DSML,
        *b" calls>",
    ]
    assert accepts(restored, sample)

    if count == 1024:
        oversized = list(encoded)
        root = list(oversized[2])
        root[3] = [*root[3], ['z_1024">\n', root[3][0][1]]]
        oversized[2] = root
        with pytest.raises(ValueError, match="invalid DSML policy"):
            import_schema(vocab, oversized)

        tools_1025 = [
            {"name": f"t_{i:04d}", "custom": False, "schema": None}
            for i in range(1025)
        ]
        with (
            pytest.raises(CompileLimit, match="tool count"),
            compile_budget(time.monotonic() + 10.0),
        ):
            compile_graph(
                vocab,
                {"tools": tools_1025, "parallel": False, "prefilled": False},
                plan_only=False,
            )
