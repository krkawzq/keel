# Keel Engine Python SDK

`keel-engine` is a lightweight, zero-patch Python SDK implementing the Keel
Engine IPC v1 control socket, binary message codec, shared-memory rings, and
request engine coordinator. It runs on Linux with CPython 3.11+ and system
`libatomic.so.1`, requiring no extra runtime dependencies or compiler for IPC.
Optional CUDA tensor views load PyTorch and CUDA bindings on demand.

> [!NOTE]
> Use this package to connect **unmodified upstream vLLM or SGLang** over
> request-level Engine IPC. For step-level DeepSeek-V4.1 execution, Hopper
> (`sm_90a`) CUDA kernels, and elastic P/D VMM support, see
> [engines/vllm/README.md](../engines/vllm/README.md).

## Run a standalone replica listener

Use a Python environment with SGLang or vLLM installed. Install this package
(`uv pip install -e python/`) or add `python/` to `PYTHONPATH`, then launch a
standalone listener:

```sh
python -m keel_engine --adapter sglang --model-path "$MODEL" --model-id demo \
  --max-seqs 8 --control-uds "$SOCKET" \
  --config-json '{"cache_scope":"demo","native_args":{"tp_size":1,"context_length":4096,"mem_fraction_static":0.7,"chunked_prefill_size":2048,"disable_cuda_graph":true}}'

python -m keel_engine --adapter vllm --model-path "$MODEL" --model-id demo \
  --max-seqs 8 --control-uds "$SOCKET" \
  --config-json '{"cache_scope":"demo","native_args":{"max_model_len":4096,"enforce_eager":true,"skip_tokenizer_init":true}}'
```

When spawned by a Rust Keel node, omit `--control-uds`; the parent passes a
connected Unix stream socket via `KEEL_ENGINE_FD`. Only node rank `0` exposes
an IPC endpoint. Each rank runs in its own process with identical model and
topology settings and distinct zero-based `native_args.node_rank`. For
multi-node SGLang, configure `nnodes`, `dist_init_addr`, `tp_size`, `pp_size`,
and `ep_size` in `native_args`.

## Serve chat through the Rust gateway

From the repository root, build the standalone gateway examples and point them
at a local ByteLevel checkpoint and your backend Python interpreter:

```sh
cargo build --locked -p keel-models --no-default-features \
  --example native_sglang --example native_vllm

target/debug/examples/native_sglang all-in-one \
  --bind 127.0.0.1:8000 --model-id demo --model-path "$MODEL" --cuda-devices 0 \
  --model-option python_bin="$SGLANG_PYTHON" --model-option keel_python_dir="$PWD/python" \
  --model-option context_length=4096 --model-option disable_cuda_graph=true \
  --model-option mem_fraction_static=0.5 --model-option 'terminal_tokens=<|im_end|>,<|endoftext|>'

target/debug/examples/native_vllm all-in-one \
  --bind 127.0.0.1:8000 --model-id demo --model-path "$MODEL" --cuda-devices 0 \
  --model-option python_bin="$VLLM_PYTHON" --model-option keel_python_dir="$PWD/python" \
  --model-option max_model_len=4096 --model-option enforce_eager=true \
  --model-option gpu_memory_utilization=0.5 --model-option 'terminal_tokens=<|im_end|>,<|endoftext|>'
```

Query the gateway via OpenAI Chat Completions (set `"stream": false` for a
single JSON response):

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"demo","messages":[{"role":"user","content":"What is the capital of France?"}],"temperature":0,"max_tokens":48,"stream":true}'
```

Both examples launch a Hybrid replica by default. The first entry in
`terminal_tokens` is EOS and remaining entries are stop tokens (CSV or JSON
array). Setting `keel_python_dir` prepends this SDK to `PYTHONPATH`; omitting
it for `native_vllm` selects `python -m vllm.keel --model-impl native_vllm`,
which expects a vLLM checkout configured via [engines/vllm/apply.sh](../engines/vllm/apply.sh)
(`vllm_keel_dir`). Set at most one of `keel_python_dir` or `vllm_keel_dir`.

## Request semantics and custom engines

In request-engine mode, the backend owns local batching, KV cache allocation,
and parallelism while Keel handles HTTP framing, routing, credit-based
backpressure, cancellation propagation, and cache-scope isolation.

To integrate another Python backend, implement `RequestEngine` (`offer`,
`parameters`, `outputs`, `abort`) where `outputs` yields
`(token_ids, score_entries, cached_tokens, finished)`, and drive it with
`EngineCoordinator(engine, conn).serve_forever()` (or `await ...serve()`
inside an existing `asyncio` loop).

## IPC schema validation and tests

The SDK matches [core_v1.json](../crates/keel-engine-protocol/schema/core_v1.json)
and validates the schema SHA-256 during handshake. Verify schema alignment and
run the CPU unit tests from the repository root:

```sh
python3 crates/keel-engine-protocol/scripts/gen_schema.py --check
PYTHONPATH=python pytest python/tests/test_protocol_v1.py python/tests/test_sglang_adapter.py
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
