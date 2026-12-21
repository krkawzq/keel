# SPDX-License-Identifier: Apache-2.0
"""Shared JSON graphs for responses and embedded tool arguments."""

import time
from contextlib import nullcontext

from vllm.keel.runtime.compile_budget import (
    check_budget,
    compile_budget,
    compile_timeout,
)
from vllm.keel.runtime.schema_response import (
    GraphBuilder as _GraphBuilder,
)
from vllm.keel.runtime.schema_response import (
    _compile_bitmap,
    _space,
)
from vllm.keel.runtime.schema_response import (
    _compile_overlay_row as _compile_overlay_row,
)
from vllm.keel.runtime.schema_response import (
    _compile_text_row as _compile_text_row,
)
from vllm.keel.runtime.schema_response import (
    _Dynamic as _Dynamic,
)
from vllm.keel.runtime.schema_response import (
    _exclude_ids as _exclude_ids,
)
from vllm.keel.runtime.schema_response import (
    _extra_json_base as _extra_json_base,
)
from vllm.keel.runtime.schema_response import (
    _lexical_rows as _lexical_rows,
)
from vllm.keel.runtime.schema_response import (
    _rule_structural_key as _structural_key,
)
from vllm.keel.runtime.schema_response import (
    _string_body as _string_body,
)
from vllm.keel.runtime.schema_response import (
    _SubRule as _SubRule,
)
from vllm.keel.runtime.schema_response import (
    _walk_trie_general as _walk_trie_general,
)


def _rule_structural_key(rule):
    key = _structural_key(rule)
    if not key or key[0] == "any_json":
        return key
    # Union membership is unordered. Keep array prefix positions and object
    # member names in their original structural keys.
    return frozenset(key)


def scalar_layout(rule, name=b"", required=True):
    from vllm.keel.runtime.schema_plan import _scalar

    entries = rule.entries
    if len(entries) > 1 and ("number", None) in entries:
        # An unrestricted number already includes every integer syntax.
        rule = _SubRule(
            [
                (kind, value)
                for kind, value in entries
                if kind != "integer" and (kind != "number" or value is None)
            ]
        )
    return _scalar(rule, name, required)


class GraphBuilder(_GraphBuilder):
    """Share a value graph only for the same return node and bitmap offset."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.values = {}

    def bind(self, node, rule, tail, bit_offset):
        if id(rule) in self.active or len(self.active) >= 6:
            raise _Dynamic
        if self.active and any(kind in ("object", "array") for kind, _ in rule.entries):
            key = _rule_structural_key(rule)
            if key is None:
                raise _Dynamic
            cache_key = key, tail, bit_offset
            if cache_key in self.values:
                node.copy_edges_from(self.values[cache_key], skip=b" \t\r\n")
                return
            super().bind(node, rule, tail, bit_offset)
            if not self.extra_hooks:
                self.values[cache_key] = node
        else:
            super().bind(node, rule, tail, bit_offset)

    def _array(self, node, data, tail, bit_offset):
        from vllm.keel.runtime.schema_nodes import _Node

        prefix, item, low, high = data
        if prefix or high is None or not 16 < high <= 64:
            return super()._array(node, data, tail, bit_offset)
        # The count is implicit in the continuation. Reserve before expanding
        # the item so nested bounds cannot multiply without limit.
        self.reserve(4 * (high + 1))
        after = _space(node.add(b"["))
        if low == 0:
            after.add(b"]", tail)
        for count in range(1, high + 1):
            value = after if count == 1 else _space(after.add(b","))
            after = _space(_Node())
            if count >= low:
                after.add(b"]", tail)
            if count < high:
                after.add(b",")
            self.bind(value, item, after, bit_offset)


def compile_response(vocab, payload, host_factory):
    from vllm.keel.runtime.schema_nodes import _Node
    from vllm.keel.runtime.schema_plan import _Compiler, compile_json_schema

    from .constraint_plan import link_native, linker_library

    if payload == {"type": "object"}:
        return compile_json_schema(vocab, payload, host_factory=host_factory)
    rule = _Compiler(payload).build()
    entry, end = _space(_Node()), _space(_Node())
    builder = GraphBuilder(scalar_layout, end_node=end)
    try:
        # Direct graph construction also bounds structural key expansion.
        # Admission owns a single shared budget across binding and linking.
        with (
            compile_budget(time.monotonic() + compile_timeout())
            if check_budget(0) == float("inf")
            else nullcontext()
        ):
            builder.bind(entry, rule, end, 0)
        if not builder.extra_hooks and linker_library(vocab):
            plan = link_native(vocab, entry, builder, end=end)
        else:
            plan = _compile_bitmap(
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
        if plan is not None:
            return plan
    except _Dynamic:
        pass
    return host_factory(vocab, rule) if host_factory else None
