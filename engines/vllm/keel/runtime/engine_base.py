# SPDX-License-Identifier: Apache-2.0
"""Shared engine negotiation, rank receipts and resource ownership."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from dataclasses import dataclass

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.cuda_vmm import (
    AuxSharedBufferMapping,
    KvPoolMapping,
    attach_region_mapping,
)

from .elastic import ElasticEngine
from .extensions import CONSTRAINT, CONTROL_GATE, Registry, validate_candidates


class ExtCallError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code, self.message = code, message


@dataclass
class AttachedKvPool:
    spec: p.RegionBinding
    mapping: KvPoolMapping

    @property
    def kind(self):
        return self.spec.kind

    @property
    def num_slots(self):
        return self.spec.slot_count

    def part_tensors(self):
        return self.mapping.part_tensors()

    def slot_part_memoryview(self, part_idx, slot):
        return self.mapping.slot_part_memoryview(part_idx, slot)

    def close(self):
        self.mapping.close()


def binding_digest(bindings):
    # serde_json serializes struct fields in declaration order, including defaults.
    values = []
    for b in sorted(
        bindings, key=lambda x: (x.region_id, x.region_gen, x.rank, x.kind)
    ):
        fields = b.to_dict()
        sharding = {
            **dict(layout="", routes=[], rank_groups=[]),
            **b.sharding,
        }
        if not sharding.get("replicated"):
            sharding.pop("replicated", None)
        fields["sharding"] = sharding
        order = (
            "region_id region_gen allocation_id view_id rank gpu_uuid kind coverage "
            "storage part_ids dtype packing slot_count backing_extent offset "
            "placements access alignment handle_kind backing sharding segmented"
        )
        values.append({k: fields[k] for k in order.split() if k in fields})
    return hashlib.sha256(
        json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def limits(context, active, tickets=4, aux=0):
    return dict(
        max_context_tokens=context,
        max_prompt_tokens=context,
        max_active_requests=active,
        max_unretired_tickets=tickets,
        max_transfer_grants=0,
        max_aux_tasks=aux,
        max_unconsumed_tokens=65536,
        max_unconsumed_bytes=16 << 20,
    )


def host_memory(rank):
    return dict(
        rank=rank,
        alloc_granularity=os.sysconf("SC_PAGE_SIZE"),
        handle_kinds=["shared_host_memfd"],
        supports_gpudirect=False,
        free_bytes=os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        post_attach_live_peak_bytes=0,
        resident_weights_bytes=0,
        resident_workspace_bytes=0,
    )


def make_offer(
    session_id,
    *,
    engine,
    model,
    vocab,
    synthetic,
    world,
    execution,
    limits,
    extensions,
    memory,
    kinds=(),
    roles=("generate",),
    handles=(),
    export=False,
    components=(),
    formats=(),
    observation=False,
    prefix=None,
    handoff=None,
    constraints=(),
    penalties=True,
    rng="none",
    max_scores=20,
    identity=None,
):
    managed = execution["owner"] == "step"
    if not managed:
        extensions = [desc for desc in extensions if desc != CONTROL_GATE]
    fp = hashlib.sha256(
        f"{engine}:{model}:{vocab}:{world}:{synthetic}".encode()
    ).hexdigest()
    ident = dict(
        engine_name=engine,
        build_id=engine,
        model_id=model,
        model_revision=model,
        weights_fingerprint=fp,
        tokenizer_id=model,
        control_tokens_digest=fp,
        vocab_size=vocab,
        numerical_config=engine,
        world_size=world,
        tp_size=world,
        pp_size=1,
        synthetic=synthetic,
        prefix_fingerprint=prefix or fp[:32],
        handoff_fingerprint=handoff or fp[32:],
    )
    ident.update(identity or {})
    owners = ["node_allocation"] if managed else ["internal"]
    if export:
        owners.append("engine_export")
    split = "produce" in roles and "consume" in roles
    moves = [
        dict(
            kind=dict(kind="none"),
            prefix_copy=False,
            live_handoff=False,
            host_store_load=False,
            early_range_copy=False,
        )
    ]
    if managed:
        moves.append(
            dict(
                kind=dict(kind="fabric"),
                prefix_copy=True,
                live_handoff=split,
                host_store_load=False,
                early_range_copy=False,
            )
        )
    return dict(
        protocol_version=p.PROTOCOL_VERSION,
        session_id=session_id,
        core_schema_digest=p.CORE_SCHEMA_DIGEST,
        identity=ident,
        limits=limits,
        execution_options=[execution],
        roles=list(roles),
        cache_options=[
            dict(
                authority="managed" if managed else "private",
                observation_feed=observation,
                supports_snapshots=False,
                supports_prefix_reuse=managed,
                supports_persistence=False,
                supports_replay=managed,
                supports_handoff=split,
                tenant_isolation=True,
            )
        ],
        backing_options=[
            dict(ownership=o, handle_kinds=list(handles), supports_host_offload=False)
            for o in owners
        ],
        movement_options=moves,
        generation=dict(
            supports_penalties=penalties,
            supports_min_p=penalties,
            supports_token_filter=penalties,
            supports_control_gate=CONTROL_GATE in extensions,
            supports_constraints=list(constraints),
            max_top_logprobs=max_scores,
            exact_resume=False,
            rng_algo=rng,
        ),
        aux=dict(
            independent_execution=False,
            max_concurrency=limits["max_aux_tasks"],
            input_formats=list(formats),
            required_components=list(components),
        ),
        extensions=extensions,
        memory=dict(ranks=memory, host_free_bytes=None, pinned_free_bytes=None),
        kv_kinds=list(kinds),
    )


def step_execution(
    modes,
    page,
    members,
    rows,
    tickets,
    width=0,
    *,
    max_host_verify_width=None,
    max_chain_depth=1,
    device_cursor_resolution=False,
):
    execution = dict(
        owner="step",
        scheduling=dict(
            fused_max_members=0,
            promoted_width=0,
            promotion_max_members=0,
            unconditional_members=0,
            adaptive_min_members=0,
            costs=None,
        ),
        modes=[m.to_json() for m in modes],
        page_tokens=page,
        max_members=members,
        max_rows=rows,
        max_tickets=tickets,
        max_chain_depth=max_chain_depth,
        device_cursor_resolution=device_cursor_resolution,
        speculation={"split_draft_verify": dict(max_width=width, uniform_width=True)}
        if width
        else "none",
        shapes=[],
        supports_masked_padding=True,
    )
    if max_host_verify_width is not None:
        if not 0 < width <= max_host_verify_width < 65535:
            raise ValueError("invalid host Verify width")
        if max_host_verify_width > width:
            execution["max_host_verify_width"] = max_host_verify_width
    return execution


def _same(actual, offered):
    if type(actual) is not type(offered):
        return False
    if isinstance(actual, dict):
        return actual.keys() == offered.keys() and all(
            _same(v, offered[k]) for k, v in actual.items()
        )
    if isinstance(actual, list):
        return len(actual) == len(offered) and all(map(_same, actual, offered))
    return actual == offered


def validate_plan(plan, offer):
    validate_candidates(offer["extensions"])
    if (
        not _same(plan["identity"], offer["identity"])
        or not isinstance(plan["roles"], list)
        or not plan["roles"]
        or any(role not in offer["roles"] for role in plan["roles"])
    ):
        raise ValueError("identity or roles not offered")
    p.validate_legal_combination(
        p.SchedulerOwner(plan["execution"]["owner"]),
        p.CacheAuthority(plan["cache"]["authority"]),
        p.BackingOwnership(plan["backing"]["ownership"]),
        plan["movement"]["kind"]["kind"],
        plan["movement"]["kind"].get("name", ""),
    )
    for name in ("generation", "aux"):
        if not _same(plan[name], offer[name]):
            raise ValueError(f"invalid {name}")
    limits = plan["limits"]
    if limits.keys() != offer["limits"].keys() or any(
        type(n) is not int or not 0 <= n <= offer["limits"][k]
        for k, n in limits.items()
    ):
        raise ValueError("invalid limits")
    for name in ("cache", "backing", "movement", "execution"):
        if not any(_same(plan[name], opt) for opt in offer[name + "_options"]):
            raise ValueError(f"unsupported {name}")
    ex = plan["execution"]
    resources = plan["resources"]
    for d in plan["extensions"]:
        d.setdefault("control_mutating", False)
        d.setdefault("control_fd_arity", [0, 0])
    if any(
        not any(_same(d, x) for x in offer["extensions"]) for d in plan["extensions"]
    ):
        raise ValueError("unsupported extension")
    Registry(plan["extensions"])
    generation = plan["generation"]
    if generation["supports_control_gate"] and CONTROL_GATE not in plan["extensions"]:
        raise ValueError("missing control gate binding")
    if generation["supports_constraints"] and CONSTRAINT not in plan["extensions"]:
        raise ValueError("missing constraint binding")
    if (
        resources["requires_kv_preservation"]
        and plan["backing"]["ownership"] != "node_allocation"
    ):
        raise ValueError("cannot preserve this backing")
    if (
        not plan["limits"]["max_active_requests"]
        or not limits["max_unconsumed_tokens"]
        or not limits["max_unconsumed_bytes"]
    ):
        raise ValueError("zero capacity")
    if ex["owner"] == "step":
        if "max_host_verify_width" in ex and not any(
            d["namespace"] == "vendor.keel"
            and d["name"] == "host_verify"
            and d["scope"] == "step"
            for d in plan["extensions"]
        ):
            raise ValueError("host Verify width requires the host Verify extension")
        if not (
            ex["page_tokens"]
            and ex["modes"]
            and ex["max_members"]
            and ex["max_rows"]
            and ex["max_tickets"]
            and plan["backing"]["handle_kinds"]
            and plan["limits"]["max_unretired_tickets"]
        ):
            raise ValueError("empty step capacity")
        if any(
            shape["mode"] not in ex["modes"]
            or not 0 < shape["token_rows"] <= ex["max_rows"]
            or not 0 < shape["member_count"] <= ex["max_members"]
            for shape in ex["shapes"]
        ):
            raise ValueError("invalid shape tuple")
        if resources["strict_graph_capture"] and not ex["shapes"]:
            raise ValueError("strict capture requires explicit shapes")
    elif not ex["max_active"] or not ex["max_delta_tokens"]:
        raise ValueError("zero request capacity")


class KeelModelEngine(ElasticEngine):
    """One scheduler owner for a session. Resource methods consume input FDs."""

    rank = 0
    tp_size = 1
    plan = None
    output_limit = 16 << 20
    step_extensions = ()
    constraint_plugins = None
    generation_decoders = None

    def set_output_limit(self, size):
        self.output_limit = size

    def load_weights(self):
        pass

    def offer(self, session_id):
        raise NotImplementedError

    def select(self, plan):
        self.plan = deepcopy(plan)
        self.registry = Registry(
            self.plan["extensions"],
            step_extensions=self.step_extensions,
            constraint_plugins=self.constraint_plugins,
            generation_decoders=self.generation_decoders,
        )
        self._attached_pools = {}
        self._aux_buffers = {}
        self._exports = {}
        self.last_ticket = 0

    def bind_region(self, spec, fds):
        self._attached_pools[spec.region_id] = AttachedKvPool(
            spec, attach_region_mapping(spec, fds)
        )

    def export_region(self, region_id, region_gen, rank, kind):
        raise ValueError("region export unsupported")

    def unbind_region(self, region_id):
        pool = self._attached_pools.pop(region_id, None)
        if pool:
            pool.close()
        if region_id in self._exports:
            os.close(self._exports.pop(region_id))

    def attach_buffer(self, spec, fd):
        self._aux_buffers[spec.buffer_id] = (
            spec,
            AuxSharedBufferMapping(fd, spec.byte_len, readonly=not spec.access.write),
        )

    def detach_buffer(self, buffer_id):
        _, mapping = self._aux_buffers[buffer_id]
        mapping.close()
        del self._aux_buffers[buffer_id]

    def buffer(self, slice_, purpose):
        spec, mapping = self._aux_buffers[slice_.buffer_id]
        if (
            spec.generation != slice_.generation
            or not spec.access.read
            or spec.purpose != purpose
            or slice_.offset + slice_.byte_len > spec.byte_len
            or not slice_.byte_len
        ):
            raise ValueError("invalid buffer slice")
        return mapping

    def prepare_rank(self, purpose):
        return dict(
            rank=self.rank,
            preserved_kv=purpose == p.PreparePurpose.REATTACH,
            mapped_region_bytes=sum(
                x.spec.backing_extent for x in self._attached_pools.values()
            ),
            post_prepare_free_bytes=host_memory(self.rank)["free_bytes"],
            captured_shapes=[],
        )

    def prepare_ranks(self, purpose):
        return [self.prepare_rank(purpose)]

    def health(self):
        return True, "ok"

    def on_session_active(self):
        pass

    def on_session_inactive(self):
        pass

    def run_batches_raw_pipelined(self, raw):
        return [
            c.encode_step_done(self.run_batch(c.decode_step_submit(x))) for x in raw
        ]

    def dispatch(self, cmd: c.RequestStart | c.Credit | c.RequestCancel | c.CacheSync):
        """Process a request command on the coordinator loop."""
        raise ValueError("request execution not selected")

    def run_batch(self, submit: c.StepSubmit) -> c.StepDone:
        raise ValueError("step execution not selected")

    def run_aux(self, cmd, cancelled=False):
        status = p.AuxItemStatus.CANCELLED if cancelled else p.AuxItemStatus.FAILED
        return c.AuxDone(
            cmd.ticket,
            True,
            [
                c.AuxItemResult(k.artifact_id, status, 0, 0, 0)
                for k in cmd.artifact_keys
            ],
        )

    def shutdown(self, drain=True):
        for key in list(getattr(self, "_aux_buffers", {}))[::-1]:
            self.detach_buffer(key)
        for key in list(getattr(self, "_attached_pools", {}))[::-1]:
            self.unbind_region(key)
