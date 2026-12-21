# CPU Quickstart

This quickstart launches an all-in-one Keel process containing the HTTP
gateway, preprocessing worker, cluster router, and disaggregated prefill and
decode replicas backed by the built-in Rust mock engine. You can exercise the
complete request, scheduling, KV handoff, and SSE streaming pipeline without a
GPU, model weights, or Python environment.

## 1. Start the mock server

After [building the serving binary](installation.md), launch it from the
repository root:

```sh
./target/debug/keel-deepseek-v41-serve all-in-one --mock --bind 127.0.0.1:8000
```

Leave this process running and open a second terminal to verify readiness and
list the served model identifiers:

```sh
export KEEL_URL=http://127.0.0.1:8000
curl -fsS "$KEEL_URL/health"
curl --retry 7 --retry-delay 1 --retry-connrefused -fsS "$KEEL_URL/ready"
curl -fsS "$KEEL_URL/v1/models"
```

Wait for HTTP `200` from `/ready` and confirm `deepseek-flash` appears in
`/v1/models`.

## 2. Send a chat request

Stream a Chat Completions response:

```sh
curl -fsSN "$KEEL_URL/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{"model":"deepseek-flash","messages":[{"role":"user","content":"Hello"}],"stream":true,"max_tokens":8}'
```

The `-N` flag disables `curl` output buffering so chunks print as they arrive.
Expect `chat.completion.chunk` SSE events, a terminal `finish_reason`, and a
closing `data: [DONE]` sentinel. Synthetic responses may include
`reasoning_content` deltas. Omit `"stream":true,` to receive a single JSON
response instead.

You can also exercise the [OpenAI Responses](../reference/http-api.md) and
Anthropic Messages endpoints on the same gateway listener.

## 3. Shut down cleanly

Press `Ctrl+C` in the server terminal to stop accepting new connections and
drain in-flight streams gracefully. If anything fails, consult
[Troubleshooting](../operations/troubleshooting.md).

## Next steps

- Run a [master and managed node](distributed-serving.md) to inspect cluster
  state, admin CLI snapshots, and the live monitoring dashboard.
- Follow the [request lifecycle](../architecture/request-lifecycle.md) to see
  how each stage interacts under the hood.
