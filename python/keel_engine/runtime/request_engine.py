# SPDX-License-Identifier: Apache-2.0
# Modified from the Apache-2.0 Keel integration. See NOTICE.
"""Credit-controlled request execution on a single event loop."""

from __future__ import annotations

import asyncio
import logging
import struct
import time
import uuid
from contextlib import aclosing
from dataclasses import dataclass, field

from keel_engine.ipc import codec as c
from keel_engine.ipc import protocol as p
from keel_engine.ipc import schema_constants as sc

from .engine_base import KeelModelEngine
from .extensions import policy


@dataclass
class Stream:
    req: c.RequestStart
    native_id: str
    tokens: int
    bytes: int
    deadline: float
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    cancelled: bool = False
    task: asyncio.Task | None = None
    sent: int = 0
    seq: int = 0
    spent: int = 0
    cached: int | None = None
    active: bool = False


def failure(code, detail):
    return p.StructuredFailure(
        p.FaultDomain.EXECUTION,
        code,
        p.FaultScope.STREAM,
        code == sc.FAULT_CODE_BUSY,
        p.MutationStatus.UNAPPLIED,
        detail,
    )


class RequestEngine(KeelModelEngine):
    """All stream mutations, including the credit check and enqueue, share one loop."""

    def namespace(self, req):
        return f"{len(self.cache_scope)}:{self.cache_scope}:{req.cache_scope}"

    def parameters(self, req, pol):
        raise NotImplementedError

    def outputs(self, st, prompt, pol, params):
        raise NotImplementedError

    def select(self, plan):
        super().select(plan)
        self.incarnation = uuid.uuid4().int & ((1 << 64) - 1)
        self.streams = {}
        self.high_water = 0
        self.cache_seq = 0
        self.pressure_seq = 0
        self.stopping = False
        self.last_pressure = time.monotonic()
        self.events = asyncio.Queue(
            maxsize=max(8, plan["limits"]["max_active_requests"] * 3)
        )
        self.wakeup = asyncio.Event()
        self.error = None

    def pressure(self):
        self.pressure_seq += 1
        now = time.monotonic()
        interval = max(1, int(1000 * (now - self.last_pressure)))
        self.last_pressure = now
        return c.PressureSample(
            self.incarnation,
            self.pressure_seq,
            interval,
            len(self.streams),
            0,
            p.ThrottleState.NORMAL,
            0,
            sum(s.sent for s in self.streams.values()),
        )

    def cache_event(self, event=None, scope=""):
        self.cache_seq += 1
        return c.CacheEvent(
            self.incarnation,
            self.cache_seq,
            p.CacheEventKind.RESET,
            p.CacheMedium.DEVICE,
            True,
            0,
            0,
            None,
            scope,
            "native",
        )

    def dispatch(self, cmd):
        if isinstance(cmd, c.CacheSync):
            self.registry.decode(cmd.ext, "operation")
            if cmd.op != p.CacheSyncOp.ACK_SEQUENCE:
                return self.cache_event(scope=cmd.scope)
            return
        sid = cmd.stream_id
        if isinstance(cmd, c.RequestStart):
            if sid <= self.high_water:
                raise ValueError("stream id reuse")
            self.high_water = sid
            cap = min(
                self.plan["execution"]["max_active"],
                self.plan["limits"]["max_active_requests"],
            )
            if len(self.streams) >= cap:
                return c.RequestDecision(
                    sid, False, failure(sc.FAULT_CODE_BUSY, "full")
                )
            deadline = (
                asyncio.get_running_loop().time() + cmd.remaining_budget_ms / 1000
            )
            st = Stream(
                cmd,
                # Prefix-matching abort APIs must target exactly one stream.
                f"{self.incarnation:x}-{sid:016x}",
                cmd.initial_credit_tokens,
                cmd.initial_credit_bytes,
                deadline,
            )
            self.streams[sid] = st
            st.task = asyncio.create_task(self._serve(st))
            st.task.add_done_callback(self._check_task)
            return
        st = self.streams.get(sid)
        if not st:
            if sid > self.high_water:
                raise ValueError("unknown stream")
            return
        if isinstance(cmd, c.Credit):
            st.tokens = max(st.tokens, cmd.cumulative_tokens)
            st.bytes = max(st.bytes, cmd.cumulative_bytes)
            st.changed.set()
        elif isinstance(cmd, c.RequestCancel) and not st.cancelled:
            st.cancelled = True
            if st.active:
                st.task.cancel()
        elif not isinstance(cmd, c.RequestCancel):
            raise ValueError("invalid request command")

    def _check_task(self, task):
        if not task.cancelled() and task.exception():
            self.error = task.exception()
            self.wakeup.set()

    async def _emit(self, msg):
        if self.stopping:
            return
        await self.events.put(msg)
        self.wakeup.set()

    def _validate(self, req):
        spec = req.spec
        lim = self.plan["limits"]
        if (
            req.role != p.ExecutionRole.GENERATE
            or req.continuation
            or req.transfer_reservation
            or req.adapter_id
            or req.artifact_spans
            or spec.prompt_len > lim["max_prompt_tokens"]
            or spec.prompt_len + spec.max_new_tokens - 1 > lim["max_context_tokens"]
        ):
            raise ValueError("unsupported request")
        self.registry.decode(req.ext, "operation")
        tokens = req.inline_tokens
        if req.token_slice:
            s = req.token_slice
            if tokens is not None or s.byte_len != 4 * spec.prompt_len or s.offset % 4:
                raise ValueError("invalid prompt slice")
            buf = self.buffer(s, "tokens")
            tokens = list(struct.unpack_from(f"<{spec.prompt_len}I", buf._mm, s.offset))
        vocab = self.plan["identity"]["vocab_size"]
        if (
            not tokens
            or len(tokens) != spec.prompt_len
            or any(t < 0 or t >= vocab for t in tokens)
        ):
            raise ValueError("invalid prompt")
        pol = policy(spec, self.registry, vocab, self.plan["generation"])
        if 56 + 8 * (pol.logprobs or 0) + 8 > self.output_limit:
            raise ValueError("one delta exceeds egress capacity")
        return tokens, pol, self.parameters(req, pol)

    async def _serve(self, st):
        req = st.req
        sid = req.stream_id
        try:
            try:
                if st.cancelled or asyncio.get_running_loop().time() >= st.deadline:
                    raise ValueError("expired")
                prompt, pol, params = self._validate(req)
            except (ValueError, KeyError, TypeError, struct.error, OverflowError):
                await self._emit(
                    c.RequestDecision(
                        sid,
                        False,
                        failure(
                            sc.FAULT_CODE_INVALID_ARGUMENT,
                            "invalid or unsupported request",
                        ),
                    )
                )
                return
            await self._emit(c.RequestDecision(sid, True))
            error = None
            outcome = p.RequestOutcome.CANCELLED
            st.active = True
            try:
                if not st.cancelled:
                    async with asyncio.timeout_at(st.deadline):
                        outcome = await self._generate(st, prompt, pol, params)
            except (asyncio.CancelledError, TimeoutError):
                st.active = False
                await self.abort(st)
            except Exception:
                logging.getLogger(__name__).exception(
                    "Generation failed for %s", st.native_id
                )
                st.active = False
                await self.abort(st)
                outcome = p.RequestOutcome.ERROR
                error = failure(
                    sc.FAULT_CODE_INTERNAL, "native output failed validation"
                )
            st.active = False
            await self._emit(
                c.RequestEnd(
                    sid,
                    st.seq,
                    st.sent,
                    outcome,
                    c.RequestUsage(len(prompt), st.sent, st.cached),
                    error,
                )
            )
        finally:
            self.streams.pop(sid, None)

    async def _generate(self, st, prompt, pol, params):
        req = st.req
        spec = req.spec
        async with aclosing(self.outputs(st, prompt, pol, params)) as outputs:
            return await self._consume_outputs(st, spec, pol, outputs)

    async def _consume_outputs(self, st, spec, pol, outputs):
        req = st.req
        async for ids, scores, cached, finished in outputs:
            if cached is not None:
                if not 0 <= cached <= spec.prompt_len:
                    raise ValueError("cached token count")
                st.cached = cached
            if len(ids) > spec.max_new_tokens - st.sent or (
                pol.logprobs is not None and len(scores) != len(ids)
            ):
                raise ValueError("invalid native output size")
            for idx, token in enumerate(ids):
                if not 0 <= token < self.plan["identity"]["vocab_size"]:
                    raise ValueError("invalid output token")
                delta = c.RequestDelta(
                    req.stream_id,
                    st.seq,
                    spec.prompt_len,
                    st.sent,
                    [token],
                    scores[idx : idx + 1],
                    st.cached,
                )
                cost = len(c.encode_ring_message(delta)[1])
                if cost > self.output_limit:
                    raise ValueError("delta exceeds negotiated limit")
                while st.tokens <= st.sent or st.bytes < st.spent + cost:
                    st.changed.clear()
                    await st.changed.wait()
                await self._emit(delta)
                st.sent += 1
                st.seq += 1
                st.spent += cost
                reason = (
                    p.RequestOutcome.EOS
                    if token in spec.eos_token_ids
                    else p.RequestOutcome.STOP
                    if token in spec.stop_token_ids
                    else p.RequestOutcome.LENGTH
                    if st.sent == spec.max_new_tokens
                    else None
                )
                if reason:
                    if not finished or idx != len(ids) - 1:
                        await self.abort(st)
                    return reason
            if finished:
                break
            # Pause pulling native chunks while either published window is full.
            while st.tokens <= st.sent or st.bytes <= st.spent:
                st.changed.clear()
                await st.changed.wait()
        raise ValueError("native stream ended without terminal token or budget")

    async def abort(self, st):
        pass

    async def stop_streams(self, timeout=5.0):
        # The coordinator has closed IPC. Unblock publishers before waiting
        # for abort hooks. No output from this session can be delivered.
        self.stopping = True
        while not self.events.empty():
            self.events.get_nowait()
        tasks = [s.task for s in self.streams.values()]
        for sid in list(self.streams):
            self.dispatch(c.RequestCancel(sid, p.CancelReason.DRAIN))
        if not tasks:
            return
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        if pending:
            for task in pending:
                task.cancel()
            raise TimeoutError("native requests failed to retire during shutdown")
        for task in done:
            if not task.cancelled():
                task.result()
