# SPDX-License-Identifier: Apache-2.0
"""Run in a dedicated process with one visible GPU and a local chat model."""

import asyncio
import struct
import sys
import time

from keel_engine.adapters.sglang import SglangRequestAdapter
from keel_engine.adapters.vllm import VllmRequestAdapter
from keel_engine.ipc import codec as c
from keel_engine.ipc import protocol as p
from keel_engine.runtime.engine_base import validate_plan


def select(engine):
    offer = engine.offer([1] * 16)
    plan = {
        key: offer[key]
        for key in ("identity", "limits", "roles", "extensions", "generation", "aux")
    }
    for name in ("execution", "cache", "backing", "movement"):
        plan[name] = offer[name + "_options"][0]
    plan["resources"] = dict(
        requires_kv_preservation=False,
        reserved_private_peak_bytes=0,
        strict_graph_capture=False,
        allow_eager_fallback_shapes=[],
    )
    validate_plan(plan, offer)
    engine.select(plan)


async def exercise(engine, prompt, tokenizer):
    select(engine)
    cached = []

    async def run(sid, length, stop=None, cancel=False, tenant="tenant"):
        ext = c.ExtWriter()
        ext.push(
            engine.registry.ids["generation", "std.scores"],
            True,
            struct.pack("<HBBI", 2, 1, 0, 0),
        )
        spec = c.GenerationSpec(
            len(prompt),
            42,
            length,
            0.0,
            1.0,
            -1,
            stop_token_ids=stop or [],
            ext=ext.to_bytes(),
        )
        cmd = c.RequestStart(
            sid,
            c.AttemptId(sid, 1, 1, 1, 1),
            p.ExecutionRole.GENERATE,
            "",
            tenant,
            prompt,
            None,
            [],
            spec,
            None,
            None,
            0,
            30000,
            1 if cancel else length,
            65536,
        )
        engine.dispatch(c.decode_ring_message(*c.encode_ring_message(cmd)))
        ids = []
        while True:
            event = await asyncio.wait_for(engine.events.get(), 35)
            event = c.decode_ring_message(*c.encode_ring_message(event))
            if isinstance(event, c.RequestDecision):
                assert event.accepted, event
            elif isinstance(event, c.RequestDelta):
                assert (
                    len(event.tokens) == 1
                    and event.sequence == len(ids)
                    and len(event.scores[0].top_scores) == 2
                ), event
                ids.extend(event.tokens)
                if cancel:
                    engine.dispatch(
                        c.RequestCancel(sid, p.CancelReason.CLIENT_DISCONNECTED)
                    )
            else:
                print(event, ids, repr(tokenizer.decode(ids)), flush=True)
                assert event.outcome == (
                    p.RequestOutcome.CANCELLED
                    if cancel
                    else p.RequestOutcome.STOP
                    if stop
                    else p.RequestOutcome.LENGTH
                ), event
                assert len(ids) == event.final_count
                cached.append(event.usage.cached_tokens)
                return ids

    ids = await run(1, 7)
    assert "Paris" in tokenizer.decode(ids)
    assert len(ids) == 7 and ids[2] not in ids[:2]
    assert await run(2, 12, [ids[2]]) == ids[:3]
    assert await run(3, 128, cancel=True) == ids[:1]
    if isinstance(engine, SglangRequestAdapter):
        assert await run(4, 7, tenant="second") == ids
        assert cached[1] > 0 and cached[3] == 0, cached
    assert not engine.streams and engine.health()[0]


def main():
    start = time.monotonic()
    name, path = sys.argv[1:]
    if name not in ("sglang", "vllm"):
        raise ValueError("expected sglang or vllm")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    prompt = tokenizer.encode(
        "<|im_start|>user\nWhat is the capital of France? Answer in a full sentence.<|im_end|>\n<|im_start|>assistant\n"
    )
    if name == "sglang":
        cls = SglangRequestAdapter
        args = dict(
            context_length=512,
            mem_fraction_static=0.2,
            chunked_prefill_size=512,
            disable_cuda_graph=True,
            attention_backend="torch_native",
            sampling_backend="pytorch",
        )
    else:
        cls = VllmRequestAdapter
        args = dict(
            max_model_len=512,
            enforce_eager=True,
            gpu_memory_utilization=0.15,
            kv_cache_memory_bytes=256 << 20,
            max_num_batched_tokens=512,
            skip_tokenizer_init=True,
        )
    engine = cls.from_kwargs(
        model_path=path,
        model_id="smoke",
        cache_scope="test",
        max_seqs=2,
        native_args=args,
    )

    async def run():
        try:
            ready = time.monotonic()
            await exercise(engine, prompt, tokenizer)
            print("generation seconds", round(time.monotonic() - ready, 3), flush=True)
        finally:
            if getattr(engine, "streams", None):
                await engine.stop_streams()

    try:
        asyncio.run(run())
    finally:
        engine.shutdown()
    print(name, "PASS", round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
