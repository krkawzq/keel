# SPDX-License-Identifier: Apache-2.0
"""JSON plans shared with the tool-envelope compiler."""

from vllm.keel.runtime.constraint_plan import Plan, Vocab
from vllm.keel.runtime.json_plan import (
    _lexicon as _lexicon,
    compile_json_object as compile_json_object,
    compile_json_value as _compile_json_value,
)


def compile_json_value(vocab: Vocab) -> Plan:
    """Stop at the parameter close prefix before the native marker."""
    return _compile_json_value(vocab, terminator=b"</")
