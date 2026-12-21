# SPDX-License-Identifier: Apache-2.0
"""Credit-controlled request execution on an AsyncLLM event loop."""

from __future__ import annotations

import hashlib
import json
import math

from vllm.keel.ipc import codec as c
from vllm.keel.ipc import protocol as p

from .engine_base import limits, make_offer
from .extensions import GENERATION
from .request_engine import (
    RequestEngine as RequestEngine,
    Stream as Stream,
    failure as failure,
)

_DEFAULT_MAX_SEQS = 16


class VllmRequestAdapter(RequestEngine):
    """Private generation with tenant isolation inside a deployment namespace."""

    def __init__(
        self,
        llm,
        *,
        model_id,
        vocab_size,
        cache_scope,
        max_active=_DEFAULT_MAX_SEQS,
        max_context=4096,
        max_logprobs=20,
        identity=None,
        kv_events=False,
    ):
        self.llm = llm
        self.cache_scope = cache_scope
        self.model_id = model_id
        self.vocab_size = vocab_size
        self.identity = identity
        self.max_active = max_active
        self.max_context = max_context
        self.max_logprobs = max_logprobs
        self.kv_events = kv_events
        self.owns_engine = False

    @staticmethod
    def engine_args(
        *,
        model_path,
        cache_scope,
        max_seqs=_DEFAULT_MAX_SEQS,
        native_args=None,
        idle_gpu_utilization=None,
        **kwargs,
    ):
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.keel.runtime.gpu_idle import validate_idle_gpu_utilization

        if not model_path or not cache_scope:
            raise ValueError("native generation requires model_path and cache_scope")
        resolved_args = dict(native_args or {})
        idle_util = validate_idle_gpu_utilization(idle_gpu_utilization)
        if idle_gpu_utilization is not None and hasattr(
            AsyncEngineArgs, "gpu_idle_power"
        ):
            resolved_args["gpu_idle_power"] = idle_util
            # This travels with the engine config to spawned workers, even
            # when the process has already frozen its environment cache.
            resolved_args["additional_config"] = {
                **(resolved_args.get("additional_config") or {}),
                "keel_idle_power_control": idle_util is not None,
            }
        return AsyncEngineArgs(model=model_path, max_num_seqs=max_seqs, **resolved_args)

    @staticmethod
    def is_headless_member(kwargs):
        return (kwargs.get("native_args") or {}).get("node_rank", 0) != 0

    @classmethod
    def run_member(cls, **kwargs):
        """A worker participates in the leader's MP executor without an IPC endpoint."""
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        config = cls.engine_args(**kwargs).create_engine_config(headless=True)
        parallel = config.parallel_config
        if (
            parallel.node_rank_within_dp <= 0
            or parallel.data_parallel_size != 1
            or parallel.distributed_executor_backend != "mp"
        ):
            raise ValueError("expected a non-leader native MP execution member")
        executor = MultiprocExecutor(config, monitor_workers=False)
        try:
            executor.start_worker_monitor(inline=True)
        finally:
            executor.shutdown()

    @classmethod
    def from_kwargs(
        cls,
        *,
        model_path,
        cache_scope,
        max_seqs=_DEFAULT_MAX_SEQS,
        model_id=None,
        native_args=None,
        idle_gpu_utilization=None,
        **kwargs,
    ):
        from vllm.v1.engine.async_llm import AsyncLLM

        args = cls.engine_args(
            model_path=model_path,
            cache_scope=cache_scope,
            max_seqs=max_seqs,
            native_args=native_args,
            idle_gpu_utilization=idle_gpu_utilization,
        )
        llm = AsyncLLM.from_engine_args(args)
        try:
            cfg = llm.vllm_config.model_config
            engine = cls(
                llm,
                model_id=model_id or model_path,
                vocab_size=cfg.get_vocab_size(),
                cache_scope=cache_scope,
                max_active=max_seqs,
                max_context=cfg.max_model_len,
                max_logprobs=max(0, min(20, cfg.max_logprobs)),
            )
            engine.owns_engine = True
            return engine
        except Exception:
            llm.shutdown()
            raise

    def shutdown(self, drain=True):
        super().shutdown(drain)
        if self.owns_engine:
            self.owns_engine = False
            self.llm.shutdown()

    def health(self):
        ready = not getattr(self.llm, "errored", False)
        return ready, "ok" if ready else "native engine failed"

    def pressure(self):
        ready, reason = self.health()
        if not ready:
            raise RuntimeError(reason)
        return super().pressure()

    def publish_kv_events(self, events):
        """Receive a native batch on the coordinator loop, resetting on overflow."""
        if not self.plan["cache"]["observation_feed"]:
            raise ValueError("cache observation not selected")
        for event in events:
            if self.events.full():
                self._cache_gap = True
                self.wakeup.set()
                return
            if getattr(self, "_cache_gap", False):
                break
            self.events.put_nowait(self.cache_event(event))
            self.wakeup.set()

    def offer(self, session_id):
        return make_offer(
            session_id,
            engine="vllm-async",
            model=self.model_id,
            vocab=self.vocab_size,
            world=1,
            synthetic=False,
            limits=limits(self.max_context, self.max_active, 1),
            execution=dict(
                owner="request",
                max_active=self.max_active,
                max_queued=0,
                max_delta_tokens=1,
                resume="none",
            ),
            memory=[],
            extensions=GENERATION,
            observation=self.kv_events,
            identity=self.identity,
            max_scores=self.max_logprobs,
            rng="vllm",
        )

    def parameters(self, req, pol):
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        sp = pol.sampling
        if (
            (self.kv_events and req.cache_scope != self.cache_scope)
            or (sp.repetition_penalty != 1 and not pol.history_scope)
            or pol.constraint
            or pol.starts_in_reasoning
            or 0 < sp.temperature < 1e-5
        ):
            raise ValueError("unsupported scope or policy")
        banned = set(pol.banned_tokens)
        return SamplingParams(
            n=1,
            temperature=sp.temperature,
            top_p=sp.top_p,
            top_k=sp.top_k,
            seed=sp.seed,
            max_tokens=req.spec.max_new_tokens,
            min_p=pol.min_p,
            repetition_penalty=sp.repetition_penalty,
            presence_penalty=sp.presence_penalty,
            frequency_penalty=sp.frequency_penalty,
            logprobs=pol.logprobs,
            logit_bias=pol.biases or None,
            allowed_token_ids=[i for i in range(self.vocab_size) if i not in banned]
            if banned
            else None,
            stop_token_ids=list(
                dict.fromkeys(req.spec.eos_token_ids + req.spec.stop_token_ids)
            ),
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )

    async def outputs(self, st, prompt, pol, params):
        # Block events are bound to exactly one scope. Without that feed the
        # router supplies a tenant namespace for each request, including empty.
        namespace = self.cache_scope
        if not self.kv_events:
            namespace = f"{len(namespace)}:{namespace}:{st.req.cache_scope}"
        source = self.llm.generate(
            {"prompt_token_ids": prompt, "cache_salt": namespace},
            params,
            st.native_id,
            priority=st.req.priority,
        )
        try:
            async for item in source:
                if item.request_id != st.native_id or len(item.outputs) != 1:
                    raise ValueError("expected one sequence")
                out = item.outputs[0]
                if out.index != 0 or out.finish_reason not in (None, "length", "stop"):
                    raise ValueError("native failure")
                if len(out.token_ids) > self.plan["limits"]["max_unconsumed_tokens"]:
                    raise ValueError("native backlog exceeded")
                scores = []
                if pol.logprobs is not None:
                    for token, row in zip(
                        out.token_ids, out.logprobs or [], strict=True
                    ):
                        pairs = sorted(
                            ((k, x.logprob) for k, x in row.items()),
                            key=lambda x: (-x[1], x[0]),
                        )
                        if any(
                            not math.isfinite(v) or not 0 <= k < self.vocab_size
                            for k, v in pairs
                        ):
                            raise ValueError("bad native score")
                        scores.append(
                            c.ScoreEntry(row[token].logprob, pairs[: pol.logprobs])
                        )
                terminal = out.token_ids[-1] if out.token_ids else None
                if (
                    out.finish_reason == "stop"
                    and terminal not in params.stop_token_ids
                    or out.finish_reason == "length"
                    and st.sent + len(out.token_ids) != st.req.spec.max_new_tokens
                ):
                    raise ValueError("inconsistent native stop")
                cached = getattr(item, "num_cached_tokens", None)
                yield (
                    out.token_ids,
                    scores,
                    None if cached == -1 else cached,
                    item.finished,
                )
                if not item.finished:
                    while st.tokens <= st.sent or st.bytes <= st.spent:
                        st.changed.clear()
                        await st.changed.wait()
        finally:
            await source.aclose()

    async def abort(self, st):
        await self.llm.abort(st.native_id)

    @staticmethod
    def connector_hooks(connector):
        """Expose callable verification sites only. No movement rights are inferred."""
        names = (
            "update_state_after_alloc",
            "start_load_kv",
            "wait_for_layer_load",
            "request_finished",
            "get_finished",
            "get_block_ids_with_load_errors",
            "take_failed_loads",
        )
        return {n: getattr(connector, n, None) for n in names}

    def cache_event(self, event=None, scope=""):
        if scope and scope != self.cache_scope:
            raise ValueError("cache scope mismatch")
        name = type(event).__name__
        if not hasattr(self, "_blocks") or event is None or name == "AllBlocksCleared":
            self._blocks = {}
        if event is None or name == "AllBlocksCleared":
            return super().cache_event(scope=self.cache_scope)
        group = event.group_idx or 0
        medium = {"CPU": p.CacheMedium.HOST, "DISK": p.CacheMedium.DISK}.get(
            str(event.medium).upper(), p.CacheMedium.DEVICE
        )

        def key(x):
            if isinstance(x, bytes) and len(x) == 32:
                return x
            return hashlib.sha256(repr(x).encode()).digest()

        keys = [key(x) for x in event.block_hashes]
        if not keys or len(self._blocks) + len(keys) > 65536:
            return self.cache_event()
        parent = None
        depth = 0
        if name == "BlockStored":
            kind = p.CacheEventKind.STORE
            if event.parent_block_hash is not None:
                parent = key(event.parent_block_hash)
                previous = self._blocks.get((group, parent))
                if not previous:
                    return self.cache_event()
                depth = previous[1]
            meta = {
                k: getattr(event, k, None)
                for k in (
                    "lora_id",
                    "lora_name",
                    "locality",
                    "ownership",
                    "block_size",
                    "kv_cache_spec_kind",
                    "kv_cache_spec_sliding_window",
                )
            }
            meta["extra_digest"] = hashlib.sha256(
                repr(event.extra_keys).encode()
            ).hexdigest()
            space = "vllm.native:" + json.dumps(
                meta, sort_keys=True, separators=(",", ":")
            )
            for k in keys:
                depth += 1
                self._blocks[group, k] = (space, depth)
        elif name == "BlockRemoved":
            kind = p.CacheEventKind.REMOVE
            spaces = {self._blocks.pop((group, k), (None, 0))[0] for k in keys}
            if len(spaces) != 1 or None in spaces:
                return self.cache_event()
            space = spaces.pop()
        else:
            raise ValueError("unsupported KV event")
        self.cache_seq += 1
        return c.CacheEvent(
            self.incarnation,
            self.cache_seq,
            kind,
            medium,
            False,
            group,
            depth,
            parent,
            self.cache_scope,
            space,
            keys,
        )
