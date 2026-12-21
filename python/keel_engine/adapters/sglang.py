# SPDX-License-Identifier: Apache-2.0
"""Token-only SGLang generation via the in-process tokenizer manager."""

from __future__ import annotations

import inspect
import math
import os

from keel_engine.ipc import codec as c
from keel_engine.ipc.schema_constants import PENALTY_HISTORY_SCOPE_OUTPUT_ONLY
from keel_engine.runtime.engine_base import limits, make_offer
from keel_engine.runtime.extensions import GENERATION
from keel_engine.runtime.request_engine import RequestEngine


def _accepts(factory, key):
    fields = getattr(factory, "__struct_fields__", None)
    if fields is not None:
        return key in fields
    params = inspect.signature(factory).parameters
    return key in params or any(p.kind == p.VAR_KEYWORD for p in params.values())


def _launch(model_path, max_seqs, native_args, *, member):
    import sglang

    args = dict(native_args or {})
    for key, value in dict(
        model_path=model_path,
        max_running_requests=max_seqs,
        skip_tokenizer_init=True,
        incremental_streaming_output=True,
    ).items():
        if args.get(key, value) != value:
            raise ValueError(f"conflicting {key}")
        args[key] = value
    for key, value in dict(
        tp_size=1,
        pp_size=1,
        ep_size=1,
        nnodes=1,
        node_rank=0,
        dtype="auto",
        kv_cache_dtype="auto",
    ).items():
        args.setdefault(key, value)
    if not model_path or max_seqs < 1 or not 0 <= args["node_rank"] < args["nnodes"]:
        raise ValueError("invalid model, capacity or node rank")
    if bool(args["node_rank"]) != member or (
        args["nnodes"] > 1 and not args.get("dist_init_addr")
    ):
        raise ValueError("invalid endpoint ownership or missing rendezvous")
    if member and os.environ.get("SGLANG_BLOCK_NONZERO_RANK_CHILDREN") == "0":
        raise ValueError("headless members require blocking scheduler lifetime")
    server_args = getattr(sglang.Engine, "server_args_class", sglang.Engine)
    incremental = _accepts(server_args, "incremental_streaming_output")
    if not incremental:
        del args["incremental_streaming_output"]
    return sglang.Engine(**args), incremental


class SglangRequestAdapter(RequestEngine):
    """One Keel endpoint for a native scheduler world, with private RadixCache."""

    def __init__(
        self,
        engine,
        *,
        model_id,
        cache_scope,
        vocab_size,
        max_context,
        max_active=16,
        max_logprobs=20,
        request_cls=None,
        incremental=True,
        owns_engine=False,
    ):
        if request_cls is None:
            from sglang.srt.managers.io_struct import GenerateReqInput

            request_cls = GenerateReqInput
        if (
            not cache_scope
            or not model_id
            or min(vocab_size, max_context, max_active) < 1
        ):
            raise ValueError("invalid model or capacity")
        self.engine = engine
        self.manager = engine.tokenizer_manager
        self.request_cls = request_cls
        self.key = next(
            (k for k in ("extra_key", "cache_salt") if _accepts(request_cls, k)), None
        )
        if self.key is None:
            raise ValueError("SGLang request has no tenant cache key")
        self.priority = _accepts(request_cls, "priority")
        # Resolve the API shape before submission. Retrying TypeError could
        # submit the same request twice after a backend failure.
        signature = inspect.signature(self.manager.generate_request)
        self.generate_args = ()
        self.generate_kwargs = {}
        try:
            signature.bind(None)
        except TypeError:
            try:
                signature.bind(None, None)
                self.generate_args = (None,)
            except TypeError:
                signature.bind(None, request=None)
                self.generate_kwargs = {"request": None}
        self.cache_scope = cache_scope
        self.model_id = model_id
        self.vocab_size = vocab_size
        self.max_context = max_context
        self.max_active = max_active
        self.max_logprobs = min(max_logprobs, vocab_size)
        self.incremental = getattr(
            self.manager, "incremental_streaming_output", incremental
        )
        self.owns_engine = owns_engine
        self.closed = False

    @classmethod
    def from_kwargs(
        cls, *, model_path, cache_scope, max_seqs, model_id=None, native_args=None
    ):
        engine, incremental = _launch(model_path, max_seqs, native_args, member=False)
        try:
            manager = engine.tokenizer_manager
            cfg = manager.model_config
            # Keel counts the last sampled token outside the resident context.
            context = getattr(manager, "context_len", None) or cfg.context_len
            return cls(
                engine,
                model_id=model_id or model_path,
                cache_scope=cache_scope,
                vocab_size=cfg.vocab_size,
                max_context=context - 1 - getattr(manager, "num_reserved_tokens", 0),
                max_active=max_seqs,
                incremental=incremental,
                owns_engine=True,
            )
        except BaseException:
            engine.shutdown()
            raise

    @classmethod
    def run_member(cls, *, model_path, max_seqs, native_args, **kwargs):
        engine, _ = _launch(model_path, max_seqs, native_args, member=True)
        engine.shutdown()

    def offer(self, session_id):
        return make_offer(
            session_id,
            engine="sglang",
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
            max_scores=self.max_logprobs,
            rng="sglang",
        )

    def parameters(self, req, pol):
        sp = pol.sampling
        if (
            pol.constraint
            or pol.starts_in_reasoning
            or pol.control_gate
            or sp.repetition_penalty > 2
            or abs(sp.presence_penalty) > 2
            or abs(sp.frequency_penalty) > 2
            # SGLang accumulates repetition penalties on generated IDs.
            or (
                sp.repetition_penalty != 1
                and pol.history_scope != PENALTY_HISTORY_SCOPE_OUTPUT_ONLY
            )
            or 0 < sp.temperature < 1e-5
        ):
            raise ValueError("unsupported policy")
        bias = {str(k): v for k, v in pol.biases.items()}
        bias.update({str(k): -math.inf for k in pol.banned_tokens})
        return dict(
            temperature=sp.temperature,
            top_p=sp.top_p,
            top_k=sp.top_k,
            min_p=pol.min_p,
            repetition_penalty=sp.repetition_penalty,
            presence_penalty=sp.presence_penalty,
            frequency_penalty=sp.frequency_penalty,
            max_new_tokens=req.spec.max_new_tokens,
            stop_token_ids=list(
                dict.fromkeys(req.spec.eos_token_ids + req.spec.stop_token_ids)
            ),
            ignore_eos=True,
            no_stop_trim=True,
            logit_bias=bias or None,
            sampling_seed=sp.seed if sp.seed < 2**63 else sp.seed - 2**64,
        )

    def _scores(self, ids, meta, k):
        if k is None or not ids:
            return []
        chosen = meta["output_token_logprobs"]
        top = meta["output_top_logprobs"] if k else [[] for _ in ids]
        if not self.incremental:
            chosen, top = chosen[-len(ids) :], top[-len(ids) :]
        rows = []
        for token, entry, candidates in zip(ids, chosen, top, strict=True):
            if token != entry[1] or not math.isfinite(entry[0]):
                raise ValueError("invalid chosen score")
            pairs = [(x[1], x[0]) for x in candidates]
            if any(
                not 0 <= t < self.vocab_size or not math.isfinite(v) for t, v in pairs
            ):
                raise ValueError("invalid top score")
            rows.append(
                c.ScoreEntry(entry[0], sorted(pairs, key=lambda x: (-x[1], x[0]))[:k])
            )
        return rows

    async def outputs(self, st, prompt, pol, params):
        kwargs = dict(
            input_ids=prompt,
            sampling_params=params,
            rid=st.native_id,
            stream=True,
            return_logprob=pol.logprobs is not None,
            top_logprobs_num=pol.logprobs or 0,
            **{self.key: self.namespace(st.req)},
        )
        if self.priority and st.req.priority:
            kwargs["priority"] = st.req.priority
        obj = self.request_cls(**kwargs)
        source = self.manager.generate_request(
            obj, *self.generate_args, **self.generate_kwargs
        )
        if inspect.isawaitable(source):
            source = await source
        previous = []
        try:
            async for item in source:
                meta = item["meta_info"]
                if meta.get("id", st.native_id) != st.native_id:
                    raise ValueError("wrong native request id")
                ids = list(item["output_ids"])
                if not self.incremental:
                    if ids[: len(previous)] != previous:
                        raise ValueError("native output prefix changed")
                    previous, ids = ids, ids[len(previous) :]
                if len(ids) > self.plan["limits"]["max_unconsumed_tokens"]:
                    raise ValueError("native backlog exceeded")
                reason = meta.get("finish_reason")
                if isinstance(reason, dict):
                    reason = reason["type"]
                if (
                    reason not in (None, "length", "stop")
                    or reason == "length"
                    and st.sent + len(ids) != st.req.spec.max_new_tokens
                    or reason == "stop"
                    and (not ids or ids[-1] not in params["stop_token_ids"])
                ):
                    raise ValueError("inconsistent native finish")
                yield (
                    ids,
                    self._scores(ids, meta, pol.logprobs),
                    meta.get("cached_tokens"),
                    reason is not None,
                )
                if reason is not None:
                    return
        finally:
            if hasattr(source, "aclose"):
                await source.aclose()

    async def abort(self, st):
        result = self.manager.abort_request(st.native_id)
        if inspect.isawaitable(result):
            await result

    def health(self):
        status = getattr(self.manager, "server_status", None)
        if (
            self.closed
            or getattr(self.manager, "gracefully_exit", False)
            or getattr(status, "name", status) in ("UnHealthy", "Down", "Failed")
        ):
            return False, "SGLang unavailable"
        return True, "ok"

    def pressure(self):
        ready, reason = self.health()
        if not ready:
            raise RuntimeError(reason)
        return super().pressure()

    def shutdown(self, drain=True):
        if self.closed:
            return
        self.closed = True
        try:
            super().shutdown(drain)
        finally:
            if self.owns_engine:
                self.engine.shutdown()
