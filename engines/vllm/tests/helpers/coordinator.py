# SPDX-License-Identifier: Apache-2.0
import os
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p
from vllm.keel.ipc.shm_ring import (
    EventFd,
    RingReader,
    RingWriter,
    SharedRings,
    create_sealed_memfd,
)
from vllm.keel.runtime.coordinator import EngineCoordinator, SlaveConn
from vllm.keel.runtime.engine_base import binding_digest, limits

REF = c.SlotRef(0, 1)
ATT = c.AttemptId(1, 1, 1, 1, 1)
RW = p.AccessRights(True, True)
FIXED = p.StorageMode.FIXED_PAGES
SPEC = c.GenerationSpec(1, 16, 8, 0.0, 1.0, -1)
NONCE = list(range(16))


def plan(offer, execution=0, backing=0):
    keys = ("identity", "roles", "generation", "aux", "limits", "extensions")
    obj = {k: offer[k] for k in keys}
    for key, index in (
        ("execution", execution),
        ("cache", 0),
        ("backing", backing),
        ("movement", 0),
    ):
        obj[key] = offer[key + "_options"][index]
    obj["resources"] = dict(
        strict_graph_capture=False,
        allow_eager_fallback_shapes=[],
        requires_kv_preservation=obj["backing"]["ownership"] == "node_allocation",
        reserved_private_peak_bytes=0,
    )
    return obj


def acquire(ref=REF, spec=SPEC):
    return c.AcquireOp(ref, ref.generation, ATT, p.ExecutionRole.GENERATE, 0, spec)


def member(action=p.StepAction.PREFILL, *, ref=REF, pos=0, k=0, producer=0, length=1):
    chain = None
    if producer:
        kind = (
            p.ChainResultKind.DRAFT_PROPOSAL
            if action == p.StepAction.VERIFY
            else p.ChainResultKind.LAST_SAMPLED
        )
        chain = c.ChainedInput(ref, producer, kind)
    return c.StepMember(
        ref,
        action,
        p.InputSource.CHAINED if chain else p.InputSource.TOKENS,
        chain,
        k,
        k + 1,
        pos,
        0,
        p.MEMBER_FLAG_SAMPLE,
        0,
        0 if chain else length,
        0,
        0,
    )


def batch(m, mode=p.ExecMode.PREFILL, tokens=None):
    rows = max(m.spec_width + 1, m.tokens_len)
    return c.StepBatch(
        p.StepShape(mode, 1, rows, 0, m.spec_width, 0),
        rows + 3,
        None,
        [m],
        tokens if tokens is not None else [10] * m.tokens_len,
        0,
        b"",
    )


def start(sid, credit=1, spec=SPEC):
    return c.RequestStart(
        sid,
        ATT,
        p.ExecutionRole.GENERATE,
        "",
        "tenant",
        [10],
        None,
        [],
        spec,
        None,
        None,
        0,
        10000,
        credit,
        4096,
    )


class Master:
    def __init__(self, sock):
        self.sock = sock
        sock.setblocking(False)
        self.mux = p.ControlMux()
        self.resources = []
        self.bound = []
        self.fds = []

    def rpc(self, method, fds=(), **data):
        idx = self.mux.send_request(self.sock, dict(method=method, **data), fds)
        return self.mux.wait_reply(self.sock, idx, timeout=15)

    def call(self, method, status, fds=(), **data):
        reply, out = self.rpc(method, fds, **data)
        self.fds.extend(out)
        assert reply.pop("status") == status, reply
        return reply

    def select(self, backing=0, *, size=65536, evt_size=None, tickets=8):
        self.offer = self.call(
            "hello",
            "offer",
            session_id=NONCE,
            protocol_version=1,
            core_schema_digest=p.CORE_SCHEMA_DIGEST,
            limits=limits(32768, 512, tickets, 8),
            build_id="test",
            node_name="test",
        )
        self.plan = plan(self.offer, backing=backing)
        selected = self.call("select", "selected", plan_id=1, plan=self.plan)
        assert selected["plan_id"] == 1
        assert selected["effective_limits"] == self.plan["limits"]
        assert selected["extension_table"] == [
            dict(schema_id=i, descriptor=d)
            for i, d in enumerate(self.plan["extensions"], 1)
        ]
        evt_size = evt_size or size
        rings, fd = SharedRings.create(size, evt_size)
        self.fds.append(fd)
        cmd = EventFd.create()
        evt = EventFd.create()
        self.resources.extend([cmd, evt, rings])
        self.call(
            "attach_ring",
            "ring_attached",
            [fd, cmd.fd, evt.fd],
            plan_id=1,
            cmd_capacity=size,
            evt_capacity=evt_size,
        )
        self.tx = RingWriter(rings, True, cmd)
        self.rx = RingReader(rings, False, cmd)

    def bind(self, export=False, *, omit_sharding=False):
        for kind in self.offer["kv_kinds"]:
            i = kind["id"]
            for row in kind["ranks"]:
                rank = row["rank"]
                if export:
                    res = self.call(
                        "export_region",
                        "region_exported",
                        region_id=i + 1,
                        region_gen=1,
                        rank=rank,
                        kind=i,
                    )
                    b = p.RegionBinding.from_dict(res["binding"])
                    assert os.fstat(self.fds[-1]).st_size == b.backing_extent
                else:
                    size = 16 * row["slot_bytes"]
                    fd = create_sealed_memfd("test", size)
                    self.fds.append(fd)
                    os.pwrite(fd, b"preserve", 0)
                    b = p.RegionBinding(
                        i + 1,
                        1,
                        i + 1,
                        1,
                        rank,
                        i,
                        p.Coverage(kind["coverage"]),
                        row["part_ids"],
                        row["dtype"],
                        row["packing"],
                        16,
                        size,
                        0,
                        [
                            p.PartPlacement(16 * x["offset"], x["len"], x["len"])
                            for x in row["parts"]
                        ],
                        RW,
                        kind["schema"]["align"],
                        p.RegionHandleKind.SHARED_HOST_MEMFD,
                        p.RegionBacking("shared_host_memfd", size),
                        sharding=p.binding_sharding(kind["schema"]),
                    )
                    body = b.to_dict()
                    if omit_sharding:
                        body.pop("sharding")
                        return self.call("bind_region", "error", [fd], **body)
                    self.call("bind_region", "region_bound", [fd], **body)
                self.bound.append(b)

    def activate(self, purpose="fresh"):
        receipt = self.call(
            "prepare",
            "prepared",
            plan_id=1,
            purpose=purpose,
            binding_digest=binding_digest(self.bound),
        )
        assert len(receipt["rank_receipts"]) == self.offer["identity"]["world_size"]
        if purpose == "reattach":
            assert receipt["preserved_kv"]
            assert all(os.pread(fd, 8, 0) == b"preserve" for fd in self.fds[1:])
        ready = self.call("activate", "ready", plan_id=1)
        assert ready["registration"]["execution"] == self.plan["execution"]
        assert self.call("health", "health_ok")["ready"]

    def submit(self, *commands):
        for cmd in commands:
            tag, raw = c.encode_ring_message(cmd)
            assert self.tx.push_buffered(tag, 0, raw)
        self.tx.flush()

    def pop(self):
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            rec = self.rx.try_pop_raw_spin(spin_us=1000)
            if rec:
                msg = c.decode_ring_message(rec[0], rec[2])
                if not isinstance(msg, c.PressureSample):
                    return msg
        raise TimeoutError("missing completion")

    def close(self):
        self.mux.close()
        self.sock.close()
        p.close_fds(self.fds)
        for x in self.resources:
            x.close()


@contextmanager
def session(engine=None):
    a, b = socket.socketpair()
    master = Master(a)
    if engine is not None:
        engine.load_weights()
        server = EngineCoordinator(engine, SlaveConn(b))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
    else:
        proc = subprocess.Popen(
            [sys.executable, "-m", "vllm.keel", "--model-impl", "dummy"],
            env={**os.environ, p.ENGINE_FD_ENV: str(b.fileno())},
            pass_fds=[b.fileno()],
        )
        b.close()
    try:
        yield master
    finally:
        master.close()
        if engine is None:
            assert proc.wait(timeout=15) == 0
        else:
            thread.join(15)
            assert not thread.is_alive()


def pages(ref=REF):
    return c.MapPagesOp(ref, 0, 1, 1, 0, RW, FIXED, [0, 1, 2])
