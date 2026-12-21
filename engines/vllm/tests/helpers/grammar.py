# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from struct import pack

import pytest

from tests.keel.helpers.constraints import NameManager, names
from tests.keel.helpers.contracts import extension
from tests.keel.helpers.coordinator import NONCE, SPEC, acquire, plan
from vllm.keel.models.deepseek_v41.schema_plan import (
    CONSTRAINT_PLUGINS,
    TOOLS_CAPABILITY,
    TOOLS_SCHEMA,
)
from vllm.keel.models.dummy import DummyModelEngine
from vllm.keel.runtime.extensions import (
    CONSTRAINT,
    CONTROL_GATE,
)

TOOLS = names("ab", prefilled=False)["payload"].encode()
CAPS = dict(
    supports_constraints=["json_object", "json_schema", TOOLS_CAPABILITY],
    supports_control_gate=True,
)


GATE = pack("<4BI2I4B4B", 0, 2, 2, 1, 0, 10, 11, 2, 1, 0, 0, 0, 0, 1, 0)


def constraint(
    fmt=6,
    payload=TOOLS,
    activation=2,
    trigger=(10,),
    bound=0xFFFFFFFF,
    fallback=0,
    backup=b"",
    digest=bytes(16),
):
    if fmt == 6:
        payload = pack("<II32s", 1, 524288, TOOLS_SCHEMA) + payload
    return (
        pack(
            "<4B3I16s",
            fmt,
            activation,
            fallback,
            len(trigger),
            bound,
            len(payload),
            len(backup),
            digest,
        )
        + pack(f"<{len(trigger)}I", *trigger)
        + payload
        + backup
    )


@pytest.fixture
def manager():
    gm = NameManager()
    try:
        yield gm
    finally:
        gm.close()


def grammar_engine(manager, raw, *, arena=None):
    class GrammarEngine(DummyModelEngine):
        constraint_plugins = CONSTRAINT_PLUGINS

        def _ensure_grammar_manager(self):
            return manager

    engine = GrammarEngine.from_kwargs(state_only=True, vocab_size=128)
    selected = plan(engine.offer(NONCE))
    selected["generation"].update(CAPS)
    selected["extensions"].extend([CONSTRAINT, CONTROL_GATE])
    engine.select(selected)
    if arena is not None:
        engine.slots.bind_grammar_arena(arena)
    ext = extension(engine.registry, "generation", "std.constraint", raw)
    ext += extension(engine.registry, "generation", "std.control_gate", GATE)
    st = engine.slots.build(acquire(spec=replace(SPEC, ext=ext)), engine)
    engine.slots.install(st)
    return engine, st
