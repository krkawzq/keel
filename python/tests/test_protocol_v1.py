# SPDX-License-Identifier: Apache-2.0
import json
import struct
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from keel_engine.ipc import codec as c
from keel_engine.ipc import protocol as p
from keel_engine.ipc import schema_constants as sc
from keel_engine.runtime.engine_base import validate_offer, validate_plan
from keel_engine.runtime.extensions import Registry
from test_sglang_adapter import make_engine, plan_for

PROTOCOL = Path(__file__).resolve().parents[2] / "crates/keel-engine-protocol"
WIRE = json.loads((PROTOCOL / "tests/fixtures/golden_wire_v1.json").read_text())


def test_core_digest():
    digest = p.compute_schema_digest((PROTOCOL / "schema/core_v1.json").read_bytes())
    assert digest == WIRE["core_schema_digest"] == sc.CORE_SCHEMA_DIGEST


def test_request_adapters_load_without_backend_packages():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            "import sys, keel_engine.cli, keel_engine.adapters\n"
            "assert not {'vllm', 'torch', 'sglang'}.intersection(sys.modules)",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


@pytest.mark.parametrize("case", WIRE["positives"], ids=lambda case: case["name"])
def test_golden_round_trip(case):
    encoded = case["tag"], bytes.fromhex(case["hex"])
    assert c.encode_ring_message(c.decode_ring_message(*encoded)) == encoded


@pytest.mark.parametrize("case", WIRE["negatives"], ids=lambda case: case["name"])
def test_malformed_wire(case):
    with pytest.raises(ValueError):
        c.decode_ring_message(case["tag"], bytes.fromhex(case["hex"]))


def test_verify_width():
    shape = p.StepShape(p.ExecMode.SPEC_VERIFY, 1, 4, 0, 3)
    member = c.StepMember(
        c.SlotRef(0, 1),
        p.StepAction.VERIFY,
        p.InputSource.TOKENS,
        None,
        2,
        3,
        0,
        0,
        0,
        0,
        3,
        0,
        0,
    )
    step = c.StepBatch(shape, 4, 3, [member], [2, 3, 4], 0, b"")
    step.validate_width(dict(split_draft_verify=dict(max_width=3, uniform_width=False)))
    for support in (
        "none",
        dict(split_draft_verify=dict(max_width=3, uniform_width=True)),
        dict(split_draft_verify=dict(max_width=2, uniform_width=False)),
    ):
        with pytest.raises(ValueError):
            step.validate_width(support)
    for invalid in (
        replace(step, verify_width=4),
        replace(step, shape=replace(shape, mode=p.ExecMode.DECODE)),
        replace(step, members=[replace(member, action=p.StepAction.DRAFT)]),
    ):
        with pytest.raises(ValueError):
            c.encode_step_submit(c.StepSubmit(1, step=invalid))
    offset = sc.KEEL_STEP_SUBMIT_HDR_BYTES + 28
    for width in (None, 3):
        msg = c.StepSubmit(1, step=replace(step, verify_width=width))
        raw = bytearray(c.encode_step_submit(msg))
        assert struct.unpack_from("<HH", raw, offset) == (
            int(width is not None),
            width or 0,
        )
        assert c.decode_step_submit(raw) == msg
    for pair in ((0, 2), (1, 0), (1, 1), (2, 2), (1, 5)):
        struct.pack_into("<HH", raw, offset, *pair)
        with pytest.raises(ValueError):
            c.decode_step_submit(raw)


def test_aux_flags_and_range():
    flags = sc.CONSTRAINT_FLAGS_HOST_CURSOR | sc.CONSTRAINT_FLAGS_IN_SELF_LOOP
    item = c.AuxItemResult(bytes(range(16)), p.AuxItemStatus.OK, flags, 9, 7, 2**63)
    msg = c.AuxDone(1, True, [item])
    raw = bytearray(c.encode_aux_done(msg))
    assert raw[sc.KEEL_AUX_DONE_HDR_BYTES :] == struct.pack(
        "<16sBB2xIQQ", item.artifact_id, int(item.status), 3, 9, 7, 2**63
    )
    assert c.decode_aux_done(raw) == msg
    raw[sc.KEEL_AUX_DONE_HDR_BYTES + 18] = 1
    with pytest.raises(ValueError):
        c.decode_aux_done(raw)
    with pytest.raises(ValueError):
        c.encode_aux_done(replace(msg, items=[replace(item, valid_offset=2**63)]))


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("execution", "max_active", 1),
        ("cache", "tenant_isolation", False),
        ("backing", "ownership", "engine_export"),
        ("movement", "prefix_copy", True),
        ("generation", "max_top_logprobs", 0),
        ("aux", "input_formats", ["unknown"]),
        ("limits", "max_unconsumed_tokens", 0),
        ("limits", "max_context_tokens", 2**32),
        ("limits", "max_active_requests", True),
        ("resources", "reserved_private_peak_bytes", -1),
        ("resources", "reserved_private_peak_bytes", 1 << 64),
        ("resources", "reserved_private_peak_bytes", False),
        ("resources", "requires_kv_preservation", 0),
        ("resources", "strict_graph_capture", "false"),
        ("resources", "allow_eager_fallback_shapes", [{}]),
        ("resources", "allow_eager_fallback_shapes", None),
    ],
)
def test_plan_rejects_unoffered_fields(section, key, value):
    offer = make_engine().offer([0] * 16)
    plan = deepcopy(plan_for(offer))
    plan[section][key] = value
    with pytest.raises(ValueError):
        validate_plan(plan, offer)


def test_candidates_and_selected_receipt():
    offer = make_engine().offer([0] * 16)
    offer["extensions"] = list(offer["extensions"])
    first = offer["extensions"][0]
    alternate = dict(first, schema_digest="ab" * 32)
    offer["extensions"].append(alternate)
    plan = deepcopy(plan_for(make_engine().offer([0] * 16)))
    plan["extensions"][0] = alternate
    plan["limits"]["max_active_requests"] = 1
    validate_plan(plan, offer)
    selected = dict(
        plan_id=5,
        effective_limits=plan["limits"],
        extension_table=Registry(plan["extensions"]).table,
    )
    p.validate_selected(selected, 5, plan)
    for bad in (
        dict(selected, plan_id=2),
        dict(selected, effective_limits=offer["limits"]),
        dict(selected, extension_table=selected["extension_table"][::-1]),
    ):
        with pytest.raises(ValueError):
            p.validate_selected(bad, 5, plan)
    for bad_id in (0, False, True, 1 << 64):
        with pytest.raises(ValueError):
            p.validate_selected(dict(selected, plan_id=bad_id), bad_id, plan)
    plan["extensions"].append(first)
    with pytest.raises(ValueError):
        validate_plan(plan, offer)
    plan["extensions"] = [dict(first, required=False)]
    with pytest.raises(ValueError):
        validate_plan(plan, offer)
    offer["extensions"].append(dict(first, max_bytes=1))
    with pytest.raises(ValueError):
        validate_offer(offer, offer["session_id"])


def test_tlv_directions_cardinality_and_flags():
    scoped = make_engine().offer([0] * 16)["extensions"][0]
    one = dict(scoped, cardinality="repeated", max_bytes=1)
    other = dict(scoped, direction="engine_to_node")
    registry = Registry([one, other])
    for pair in (
        [one, dict(one, direction="bidirectional")],
        [dict(one, direction="bidirectional"), other],
    ):
        with pytest.raises(ValueError):
            Registry(pair)
    writer = c.ExtWriter()
    writer.push(1, True, b"a")
    writer.push(42, False, b"")
    writer.push(1, True, b"b")
    assert registry.decode(writer.to_bytes(), "generation") == {
        "std.penalties": [b"a", b"b"]
    }
    for idx, required, data in (
        (1, True, b"xy"),
        (1, False, b"a"),
        (2, True, b"x"),
        (42, True, b""),
    ):
        writer = c.ExtWriter()
        writer.push(idx, required, data)
        with pytest.raises(ValueError):
            registry.decode(writer.to_bytes(), "generation")
    writer = c.ExtWriter()
    writer.push(2, True, b"x")
    assert registry.decode(writer.to_bytes(), "generation", "engine_to_node") == {
        "std.penalties": b"x"
    }
    with pytest.raises(ValueError):
        registry.decode(writer.to_bytes() * 2, "generation", "engine_to_node")


def test_tlv_count_limit():
    writer = c.ExtWriter()
    for _ in range(65535):
        writer.push(1, False, b"")
    with pytest.raises(c.ExtError):
        writer.push(1, False, b"")
    with pytest.raises(c.ExtError):
        c.iter_ext_records(writer.to_bytes() + writer.to_bytes()[:8])


def test_custom_constraint_and_aux_metadata():
    digest = bytes(range(32))
    value = c.StdConstraint(
        sc.CONSTRAINT_FORMAT_CUSTOM,
        sc.CONSTRAINT_ACTIVATION_TRIGGERED,
        "é",
        bytes(range(16)),
        (4, 5),
        6,
        (sc.CONSTRAINT_FORMAT_JSON_OBJECT, ""),
        (1, 2, digest),
    )
    raw = c.encode_std_constraint(value)
    assert value.capability() == f"custom:1:{digest.hex()}:2"
    assert struct.unpack_from("<I", raw, 8) == (42,)
    assert raw[40:80] == struct.pack("<II32s", 1, 2, digest)
    assert c.decode_std_constraint(raw) == value
    assert c.decode_constraint_compile(struct.pack("<II2I", 2, 0, 8, 9) + raw) == (
        (8, 9),
        None,
        value,
    )
    locator = c.ProgramLocator(digest, b"keel-kcp-broker-0")
    assert locator.address == b"\0keel-kcp-broker-0"
    compiled_meta = c.encode_constraint_compile((8, 9), value, locator)
    assert c.decode_constraint_compile(compiled_meta) == ((8, 9), locator, value)
    assert c.CONSTRAINT_PREPARE.pack(5, 6, 7) == struct.pack("<IIQ", 5, 6, 7)
    for offset, byte in ((0, 7), (2, 6), (40, 0), (44, 1)):
        bad = bytearray(raw)
        bad[offset] = byte
        with pytest.raises(ValueError):
            c.decode_std_constraint(bad)
    with pytest.raises(ValueError):
        c.decode_constraint_compile(struct.pack("<II", 17, 0) + raw)
    for bad_loc in (
        b"BAD!" + digest + b"ok",
        b"KCP1" + digest,
        b"KCP1" + digest + b"a\x00b",
        b"KCP1" + digest + "é".encode(),
        b"KCP1" + digest + b"x" * 108,
    ):
        with pytest.raises(ValueError):
            c.decode_constraint_compile(
                struct.pack("<II", 0, len(bad_loc)) + bad_loc + raw
            )
    for custom in (None, (1, 1, digest), (1, 2, bytes(32)), (0, 2, digest)):
        with pytest.raises(ValueError):
            c.encode_std_constraint(replace(value, custom=custom))
    assert all(
        desc["scope"] != "aux" for desc in make_engine().offer([0] * 16)["extensions"]
    )


def test_extensions_policy_and_vllm_helpers():
    from keel_engine.adapters.vllm import VllmRequestAdapter
    from keel_engine.ipc.shm_ring import F_SEAL_WRITE
    from keel_engine.runtime.extensions import (
        CONSTRAINT,
        CONSTRAINT_COMPILE,
        CONSTRAINT_PREPARE,
        StepExtension,
        descriptor,
        policy,
    )

    assert F_SEAL_WRITE == 0x0008
    assert CONSTRAINT_COMPILE["scope"] == "aux"
    assert CONSTRAINT_PREPARE["scope"] == "aux"
    assert VllmRequestAdapter.is_headless_member({"native_args": {"node_rank": 1}})
    assert not VllmRequestAdapter.is_headless_member({"native_args": {"node_rank": 0}})
    assert not VllmRequestAdapter.is_headless_member({})

    step_ext = descriptor("vendor.test.hint", "step", 16, "u32")
    reg = Registry(
        [CONSTRAINT, step_ext],
        step_extensions=[StepExtension(step_ext, pipelined_safe=True)],
    )
    w = c.ExtWriter()
    w.push(reg.ids["step", "vendor.test.hint"], True, b"1234")
    assert reg.prefill_safe(w.to_bytes())

    constraint_raw = c.encode_std_constraint(
        c.StdConstraint(
            sc.CONSTRAINT_FORMAT_JSON_OBJECT,
            sc.CONSTRAINT_ACTIVATION_IMMEDIATE,
            "",
            bytes(range(16)),
        )
    )
    gw = c.ExtWriter()
    gw.push(reg.ids["generation", "std.constraint"], True, constraint_raw)
    spec = c.GenerationSpec(2, 1, 4, 0.0, 1.0, -1, [], [], gw.to_bytes())
    caps = dict(
        supports_penalties=False,
        supports_min_p=False,
        supports_token_filter=False,
        supports_control_gate=False,
        supports_constraints=["json_object"],
        max_top_logprobs=0,
    )
    pol = policy(spec, reg, 100, caps)
    assert pol.constraint is not None and pol.constraint["type"] == "json_object"
    with pytest.raises(ValueError):
        policy(spec, reg, 100, dict(caps, supports_constraints=[]))


def test_repetition_penalty_histories(monkeypatch):
    import sys
    from types import SimpleNamespace
    from keel_engine.adapters.vllm import VllmRequestAdapter
    from keel_engine.runtime.extensions import Policy, SamplingParams
    from test_sglang_adapter import start

    monkeypatch.setitem(
        sys.modules,
        "vllm.sampling_params",
        SimpleNamespace(
            RequestOutputKind=SimpleNamespace(DELTA="delta"),
            SamplingParams=SimpleNamespace,
        ),
    )
    sg = make_engine()
    vl = VllmRequestAdapter(None, model_id="test", vocab_size=100, cache_scope="cache")
    sampling = SamplingParams(repetition_penalty=1.25)
    prompt = Policy(sampling, sc.PENALTY_HISTORY_SCOPE_PROMPT_AND_OUTPUT)
    output = Policy(sampling, sc.PENALTY_HISTORY_SCOPE_OUTPUT_ONLY)
    assert vl.parameters(start(), prompt).repetition_penalty == 1.25
    assert sg.parameters(start(), output)["repetition_penalty"] == 1.25
    with pytest.raises(ValueError):
        sg.parameters(start(), prompt)
    with pytest.raises(ValueError):
        vl.parameters(start(), output)
