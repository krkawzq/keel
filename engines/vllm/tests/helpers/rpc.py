# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import struct
from dataclasses import asdict

import pytest

from tests.keel.helpers.coordinator import (
    ATT,
    NONCE,
    REF,
    plan,
)
from tests.keel.helpers.elastic import dsv as dsv
from vllm.keel.models.dummy import DummyModelEngine


@pytest.fixture(params=["dummy", "dsv"])
def engine(request):
    if request.param == "dsv":
        runner = request.getfixturevalue("dsv")
        runner.prepare()
        yield runner
        return
    runner = DummyModelEngine.from_kwargs(state_only=True, elastic_pd=True)
    selected = plan(runner.offer(NONCE))
    selected["extensions"] = [
        d for d in reversed(selected["extensions"]) if d["namespace"] == "std"
    ]
    runner.select(selected)
    try:
        yield runner
    finally:
        runner.shutdown()


def call(engine, name, **params):
    value, fds = engine.ext_call(
        "std." + name, json.loads(json.dumps(params, sort_keys=True)), []
    )
    assert not fds
    return json.loads(json.dumps(value))


def sha(data):
    return list(hashlib.sha256(data).digest())


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def manifest(engine, receipt, codec, state, spec, retained):
    # Build the same five typed sections as Replica::export_cut, independently
    # of the wire reader. Sorting the final RPC simulates serde_json::Value.
    logical = dict(
        job=1,
        tier=-2,
        ingress=0,
        deadline_ns=None,
        billing=0,
        service=0,
        policy_digest=sha(b"policy"),
    )
    execution = dict(
        receipt=receipt,
        model=engine.plan["identity"],
        prompt_digest=sha(struct.pack("<I", 10) * spec.prompt_len),
        retained=retained,
        original_budget=8,
        seed=16,
        codec=codec,
    )
    cut = receipt["cut"]
    end = max(cut["kv_cursor"], cut["protected_end"])
    memory = dict(
        page_tokens=engine.page_tokens,
        kinds=sorted(engine.page_kinds),
        pages_per_kind=(end + engine.page_tokens - 1) // engine.page_tokens,
        tail_tokens=cut["kv_cursor"] % engine.page_tokens,
        ranks=engine.tp_size,
    )
    output = dict(
        epoch=1,
        retained=len(retained),
        committed=len(retained),
        frame_seq=0,
        retries_left=0,
        sealed=True,
        requires_attach=False,
        checkpoint=[],
    )
    sections = [logical, execution, memory, [], output]
    sizes = [len(compact(s)) for s in sections]
    integrity = dict(
        id=[0] * 32,
        namespace=sha(b"tenant"),
        readers=[],
        expires_ns=None,
        section_bytes=sizes,
        state_bytes=len(state),
        total_bytes=sum(sizes) + len(state),
    )
    integrity["id"] = sha(compact([1, *sections, integrity]))
    return dict(
        version=1,
        logical=logical,
        execution=execution,
        memory=memory,
        components=[],
        output=output,
        integrity=integrity,
    )


def freeze_request(prompt_len, retained, scores=False):
    return dict(
        slot=asdict(REF),
        attempt=asdict(ATT),
        owner_epoch=7,
        prompt_len=prompt_len,
        generated_count=len(retained),
        kv_cursor=1,
        protected_end=0,
        pending=retained[-1] if retained else None,
        scores=scores,
    )


def rpc(master, name, status, **params):
    idx = next(
        i
        for i, d in enumerate(master.plan["extensions"], 1)
        if d["namespace"] == "std" and d["name"] == name
    )
    return master.call(
        "ext_call", status, schema_id=idx, mutating=name != "cut_receipt", params=params
    )
