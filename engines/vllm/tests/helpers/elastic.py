# SPDX-License-Identifier: Apache-2.0
import struct
from dataclasses import replace

import pytest

from tests.keel.helpers.constraints import NameManager, names
from tests.keel.helpers.contracts import extension
from tests.keel.helpers.coordinator import NONCE, RW, SPEC, batch, member, plan
from tests.keel.helpers.frontier import _tiny_cfg
from tests.keel.helpers.grammar import GATE, constraint
from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import create_sealed_memfd
from vllm.keel.models.deepseek_v41.engine import DeepSeekV41KeelEngine
from vllm.keel.models.deepseek_v41.schema_plan import (
    CONSTRAINT_PLUGINS,
    TOOLS_CAPABILITY,
)
from vllm.keel.models.dummy import DummyEngineConfig, DummyModelEngine
from vllm.keel.runtime.extensions import CONSTRAINT, descriptor

TARGET = c.SlotRef(1, 4)


class ConstrainedDummy(DummyModelEngine):
    constraint_plugins = CONSTRAINT_PLUGINS

    def __init__(self):
        super().__init__(
            DummyEngineConfig(
                state_only=True,
                elastic_pd=True,
                forced_tokens=(10, 97, 98, 99),
                vocab_size=128,
            )
        )
        self.manager = NameManager()

    def _ensure_grammar_manager(self):
        return self.manager

    def offer(self, session_id):
        offer = super().offer(session_id)
        offer["extensions"].extend(
            [
                CONSTRAINT,
                descriptor("vendor.deepseek_v41.reasoning", "generation", 12, "v1"),
            ]
        )
        offer["generation"]["supports_constraints"] = [TOOLS_CAPABILITY]
        return offer


def _policy(registry):
    def field(name, data):
        return extension(registry, "generation", name, data)

    return replace(
        SPEC,
        prompt_len=2,
        temperature=0.7,
        top_p=0.88,
        top_k=5,
        stop_token_ids=[99],
        ext=(
            field("std.control_gate", GATE)
            + field("std.penalties", c.encode_std_penalties(1.1, 0.2, 0.3, 0))
            + field("std.min_p", c.encode_std_min_p(0.05))
            + field("vendor.deepseek_v41.reasoning", struct.pack("<III", 1, 10, 1))
            + field("std.scores", struct.pack("<HBBI", 1, 1, 0, 0))
            + field(
                "std.constraint", constraint(payload=names("abc")["payload"].encode())
            )
        ),
    )


def _next(engine, ref, ticket):
    st = engine.slots.require(ref)
    mode = p.ExecMode.DECODE if st.generated else p.ExecMode.PREFILL
    action = p.StepAction.DECODE if st.generated else p.StepAction.PREFILL
    token = st.last_sampled_token if st.generated else 9
    m = member(action, ref=ref, pos=st.position)
    submit = c.StepSubmit(ticket, [], batch(m, mode, [token]))
    return engine.run_batch(submit).results[0]


@pytest.fixture
def dsv(monkeypatch):
    monkeypatch.setenv("KEEL_DEEPSEEK_V41_ELASTIC_PD", "1")
    engine = DeepSeekV41KeelEngine(
        config=_tiny_cfg(),
        max_seqs=3,
        max_batch_tokens=64,
        dry_run=True,
        device="cpu",
    )
    engine.load_weights()
    offer = engine.offer(NONCE)
    engine.select(plan(offer))
    bind_dsv_regions(engine, offer)
    yield engine
    engine.shutdown()


def bind_dsv_regions(engine, offer):
    for kind in offer["kv_kinds"][:2]:
        i = kind["id"]
        row = kind["ranks"][0]
        size = 8 * row["slot_bytes"]
        spec = p.RegionBinding(
            i + 1,
            1,
            i + 1,
            1,
            row["rank"],
            i,
            p.Coverage.EVERY_PAGE,
            row["part_ids"],
            row["dtype"],
            row["packing"],
            8,
            size,
            0,
            [
                p.PartPlacement(8 * x["offset"], x["len"], x["len"])
                for x in row["parts"]
            ],
            RW,
            kind["schema"]["align"],
            p.RegionHandleKind.SHARED_HOST_MEMFD,
            p.RegionBacking("shared_host_memfd", size),
            sharding=p.binding_sharding(kind["schema"]),
        )
        engine.bind_region(spec, [create_sealed_memfd("elastic-kv", size)])
