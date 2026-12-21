# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 JSON lexical and pushdown transitions."""

from __future__ import annotations

import numpy as np
import pytest

from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.models.deepseek_v41.json_plan import (
    compile_json_object,
    compile_json_value,
)

_EOS = 256
_SPECIAL = [b"<eos>", b"<think>", b"</think>", b"DSML", b"<reserved>"]
_MERGED = [
    b'{"x":[',
    b'{"k":',
    b"}}}}",
    b"}}]}",
    b"}],{",
    b'": [[]{',
    b"}</",
    b'"</',
    b"}\n",
    b"{}{}",
    b"12e-3</",
    b"\xf0\x90",
    b'\x80\x80"',
]


@pytest.fixture(scope="module")
def vocab() -> Vocab:
    return Vocab(
        [bytes([c]) for c in range(256)] + _SPECIAL + _MERGED,
        eos_id=_EOS,
        think_start_id=_EOS + 1,
        think_end_id=_EOS + 2,
        dsml_id=_EOS + 3,
        default_banned_ids=[_EOS + 4],
    )


def _mask(plan: Plan, state: int, stack: int) -> np.ndarray:
    row = plan.row(state, stack)
    return np.unpackbits(
        plan.masks[plan.mask_ids[row]].view(np.uint8), bitorder="little"
    )


def _consume(plan: Plan, tokens: bytes | list[int]) -> tuple[int, int]:
    state, stack = plan.initial, 0
    for token in tokens:
        allowed = _mask(plan, state, stack)[token]
        state, stack = plan.step(state, stack, token)
        assert allowed == (state >= 0)
        if state < 0:
            break
    return state, stack


@pytest.mark.parametrize(
    "data",
    [
        b"{}",
        b'\r\n { "x" : [true, false, -0.4E-1, 20e+3, null, {"a": 5}] }',
        b'{"\\ud800\\uDC00":"\\udbff\\udfff\\u0000\\b\\t\\f\\n\\r\\/\\\\\\""}',
        '{"€":"🎲中文\uffff"}'.encode(),
        b'{"key":' + b"[" * 96 + b"{}" + b"]" * 96 + b"}",
    ],
)
def test_complete_object_ends_at_eos(vocab: Vocab, data: bytes):
    plan = compile_json_object(vocab)
    state, stack = _consume(plan, data)
    assert state >= 0 and stack == 0
    assert np.flatnonzero(_mask(plan, state, stack)).tolist() == [_EOS]


@pytest.mark.parametrize(
    "data",
    [
        b"[]",
        b"{,",
        b'{"k":}',
        b'{"k":[1,]}',
        b'{"k":{]}',
        b'{"k":0,}',
        b'{"k":01}',
        b'{"k":-.5}',
        b'{"k":2.}',
        b'{"k":3e+}',
        b'{"k":false0}',
        b'{"k":"\n"}',
        b'{"k":"\\ud888\\u0000"}',
        b'{"k":"\\udc00"}',
        b'{"k":"\xed\xa0\x80"}',
        b'{"k":"\xf4\x90\x80\x80"}',
        b'{"k":"\xc0\x80"}',
        b'{"k":"\xe0\x9f\xbf"}',
        b'{"k":"\xef"}',
    ],
)
def test_reject_impossible_prefix(vocab: Vocab, data: bytes):
    assert _consume(compile_json_object(vocab), data)[0] == -1


def test_piece_can_pop_and_replace_multiple_frames(vocab: Vocab):
    plan = compile_json_object(vocab)
    tid = vocab.decoded_tokens.index
    entries = [tid(b'{"x":['), ord("["), ord("{"), tid(b"}],{")]
    state, stack = _consume(plan, entries)
    assert state >= 0 and stack == 0b100110
    assert (state, stack) == _consume(plan, b'{"x":[[{}],{')
    entries.extend(b'"k":{')
    state, stack = _consume(plan, entries + [tid(b"}}]}")])
    assert stack == 0 and _mask(plan, state, stack)[_EOS]
    assert _consume(plan, entries + [tid(b"}}}}")])[0] == -1
    opens = [tid(b'{"k":')] * 4
    state, stack = _consume(plan, [*opens, ord("0"), tid(b"}}}}")])
    assert stack == 0 and _mask(plan, state, stack)[_EOS]


def test_tokens_must_match_in_full(vocab: Vocab):
    plan = compile_json_object(vocab)
    tid = vocab.decoded_tokens.index
    state, stack = _consume(plan, b'{"k":"')
    assert not _mask(plan, state, stack)[_EOS : _EOS + len(_SPECIAL)].any()
    tokens = [*b'{"k":"', tid(b"\xf0\x90"), tid(b'\x80\x80"'), tid(b"}\n")]
    state, stack = _consume(plan, tokens)
    assert state >= 0 and _mask(plan, state, stack)[_EOS]
    assert _consume(plan, [tid(b"{}{}")])[0] == -1
    assert _consume(plan, [*b'{"k', tid(b'": [[]{')])[0] == -1


def test_prefix_masks_do_not_confuse_outer_containers(vocab: Vocab):
    plan = compile_json_object(vocab)
    for prefix, expected in (
        (b'{"x":false', b",}"),
        (b'{"x":[false', b",]"),
        (b'{"x":[1e-', b"0123456789"),
        (b'{"x":"\\ud800\\uD', b"cdefCDEF"),
    ):
        state, stack = _consume(plan, prefix)
        mask = _mask(plan, state, stack)
        assert not mask[_EOS]
        allowed = {int(t) for t in np.flatnonzero(mask[:256])}
        assert allowed.difference(b" \t\r\n") == set(expected)


def test_json_parameter_delimiter(vocab: Vocab):
    plan = compile_json_value(vocab)
    tid = vocab.decoded_tokens.index
    for tokens in (
        [ord("{"), tid(b"}</")],
        [*b'"</', vocab.dsml_id, *b' parameter>', vocab.think_end_id, *b'"</'],
        [*b' "test', tid(b'"</')],
        [tid(b"12e-3</")],
        b'["</",true] \t</',
        b"null\n</",
    ):
        assert _consume(plan, tokens) == (1, 0)
    for control in (vocab.think_start_id, vocab.think_end_id, vocab.dsml_id):
        assert _consume(plan, [34, control, 34, 60, 47]) == (1, 0)
        assert _consume(plan, [control])[0] == -1
    assert _consume(plan, b"[0</")[0] == -1
    assert _consume(plan, b"null</x")[0] == -1


def test_session_bounds_container_depth_before_fused_token(vocab):
    from vllm.keel.runtime.grammar import GrammarSession

    session = GrammarSession(compile_json_object(vocab), vocab)
    assert session.accept_tokens(b'{"x":' + b"[" * 254) == 259
    assert session.device_plan() is None
    assert not session.accept_token(ord("["))
    assert not session.accept_token(_MERGED.index(b'{"x":[') + 256 + len(_SPECIAL))
    assert session.accept_tokens(b"0" + b"]" * 254 + b"}") == 256
    assert session.accept_token(_EOS)


def test_runtime_grammars_roundtrip_without_model_adapter():
    """Exercise import, compilation and replay in a fresh module namespace."""
    import subprocess
    import sys
    import textwrap

    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import sys

                from vllm.keel.runtime.grammar import GrammarManager, GrammarSession
                from vllm.keel.runtime.constraint_plan import Vocab

                adapter = "vllm.keel.models.deepseek_v41"
                assert adapter not in sys.modules
                vocab = Vocab([bytes([i]) for i in range(128)] + [b"<end>"], eos_id=128)
                manager = GrammarManager(vocab)
                peer = GrammarManager(vocab)
                schema = ('{"type":"object","properties":{"x":{"type":"integer"}},'
                          '"required":["x"],"additionalProperties":false}')
                recursive = '{"type":"array","items":{"$ref":"#"}}'
                try:
                    manager.warmup()
                    manager.finish_warmup()
                    for spec, prefix, suffix in [
                        ({"type": "json_object"}, b'{"x":[', b'1]}'),
                        ({"type": "json_schema", "payload": schema}, b'{"x":', b'1}'),
                        ({"type": "json_schema", "payload": recursive}, b"[[", b"]]"),
                        ({"type": "regex", "payload": "abc"}, b"a", b"bc"),
                        ({"type": "ebnf", "payload": 'root ::= "abc"'}, b"a", b"bc"),
                    ]:
                        session = manager.create_session(spec)
                        replica = peer.try_create_device_plan_session(spec)
                        if spec["type"] == "json_object" or spec.get("payload") == schema:
                            assert replica is not None
                            assert replica.accept_tokens(prefix) == len(prefix)
                            assert replica.accept_tokens(suffix) == len(suffix)
                        else:
                            assert replica is None
                        assert session.accept_tokens(prefix) == len(prefix)
                        record = session.export_portable(list(prefix))
                        restored = GrammarSession.import_portable(peer, record)
                        assert restored.export_portable(list(prefix)) == record
                        assert not restored.accept_token(ord("!"))
                        assert restored.accept_tokens(suffix) == len(suffix)
                        assert restored.accept_token(vocab.eos_id)
                        assert restored.is_terminated()
                        assert adapter not in sys.modules
                finally:
                    manager.close()
                    peer.close()
                """
            ),
        ],
        check=True,
    )
