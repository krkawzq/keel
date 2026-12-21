# SPDX-License-Identifier: Apache-2.0
"""Small deterministic token languages for scheduling and mask lifecycle tests."""

import json

import numpy as np

from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab
from vllm.keel.runtime.grammar import GrammarManager


def byte_vocab(size: int = 260) -> Vocab:
    """Give ordinary bytes and model control tokens separate IDs."""
    assert size >= 260
    return Vocab(
        [bytes([i]) for i in range(256)]
        + [f"tok_{i}".encode() for i in range(256, size - 4)]
        + [b"<think>", b"</think>", "｜DSML｜".encode(), b"<eos>"],
        think_start_id=size - 4,
        think_end_id=size - 3,
        dsml_id=size - 2,
        eos_id=size - 1,
    )


def names(*choices: str, prefilled: bool = True, **spec) -> dict:
    tools = [dict(name=name, custom=False, schema=None) for name in choices]
    return dict(
        type="deepseek_v41_tools",
        payload=json.dumps(dict(tools=tools, parallel=False, prefilled=prefilled)),
        **spec,
    )


class NameManager(GrammarManager):
    """Compile just the tool name trie to keep every expected mask explicit."""

    def __init__(self, **kwargs):
        vocab = Vocab(
            [bytes([i]) for i in range(128)],
            eos_id=127,
            dsml_id=126,
            think_end_id=125,
            think_start_id=124,
        )
        super().__init__(vocab, **kwargs)

    def _compile(self, kind: str, payload: str) -> Plan:
        if kind != "deepseek_v41_tools":
            return super()._compile(kind, payload)
        edges: list[dict[int, int]] = [{}]
        for tool in json.loads(payload)["tools"]:
            node = 0
            for token in tool["name"].encode("ascii"):
                if token not in edges[node]:
                    edges[node][token] = len(edges)
                    edges.append({})
                node = edges[node][token]
            edges[node][self.vocab.eos_id] = -1
        masks = np.zeros((len(edges), 4), np.uint32)
        offsets = [0]
        tokens = []
        targets = []
        for node, row in enumerate(edges):
            for token, target in sorted(row.items()):
                masks[node, token >> 5] |= 1 << (token & 31)
                tokens.append(token)
                targets.append(target)
            offsets.append(len(tokens))
        return Plan(
            masks=masks.view(np.int32),
            mask_ids=np.arange(len(edges), dtype=np.int32),
            offsets=np.array(offsets, np.int32),
            tokens=np.array(tokens, np.int32),
            targets=np.array(targets, np.int32),
            defaults=np.full(len(edges), -1, np.int32),
        )
