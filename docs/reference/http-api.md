# Inference HTTP API

The gateway serves HTTP/1.1. Use `GET /v1/models` to discover the configured model
identifiers. Endpoints also accept a single trailing slash and RFC 9112
absolute-form request targets. Send UTF-8 JSON to a generation endpoint and set
`stream` to `true` for server-sent events (SSE). A client that omits `stream`
receives one JSON document.

After a successful SSE response starts, the gateway writes a `: keep-alive`
comment every 15 seconds while waiting between events. Clients should ignore
comments. They do not advance model progress and do not reset the
[output tail](metrics.md#gateway-delivery). The runtime HTTP
setting `http.sse_keepalive_interval` is a duration with `secs` and `nanos`.
Set both to zero to disable comments.

## Endpoints

| Method | Path | Result |
| --- | --- | --- |
| GET, HEAD | `/health` | HTTP 200 and `{"status":"ok"}` for GET |
| GET, HEAD | `/ready` | HTTP 200 with `{"status":"ready"}` or 503 with `{"status":"not_ready"}` for GET |
| GET | `/v1/models` | A list with `data[].id`, `object`, `created` and `owned_by` |
| POST | `/v1/chat/completions` | Chat Completions message or chunks |
| POST | `/v1/responses` | Responses output items or named events |
| POST | `/v1/messages` | Messages content blocks or named events |
| POST | `/v1/messages/count_tokens` | JSON with an integer `input_tokens` |

The serving binary checks readiness for its configured model and tier. A ready
gateway can still reject a specific request for lack of capacity. The generic
`HttpServer` returns ready by default if the application installs no probe.

## Send a request

Set `KEEL_URL` to the gateway origin and `MODEL` to a returned model ID.
The examples use `jq` to quote the ID.

```sh
curl -sS "$KEEL_URL/v1/models"

jq -n --arg model "$MODEL" '{
  model: $model, messages: [{role: "user", content: "Name a prime number."}],
  max_tokens: 256, stream: true
}' | curl -sS -N -H 'Content-Type: application/json' --data-binary @- \
  "$KEEL_URL/v1/chat/completions"
```

For Messages, use the same conversation with `/v1/messages`. To estimate input
length, send the Messages request to `/v1/messages/count_tokens`. The count includes
the rendered prompt and expanded image positions. Counting skips generation
admission, so success does not guarantee that a particular output budget fits.

For Responses, pass text or an item array as `input` and use `max_output_tokens`.

```json
{"input":"Name a prime number.","max_output_tokens":256}
```

Supply conversation history on every request. The gateway implements a
[common generation subset](../concepts/request-normalization.md). It does not
host vendor tools or retrieve stored conversations by response ID.

## Tool and JSON schema limits

During preprocessing, the shared tool resolver checks declarations before
selecting tools, compiling local validators or submitting a generation job.
All tool declarations (including non-strict tools and Chat `functions`) share
structural declaration budgets because they enter prompt rendering. Constrained
schemas — strict tool parameter schemas (`strict: true`), Chat
`response_format`, Responses `text.format`, and Messages `output_config.format`
and `output_format` — additionally share tighter compiler and validator budgets,
finite numeric checks, reference-cycle checks, expansion bounds and pattern
checks. The same checks apply to token counting. An exceeded limit returns HTTP
400 with `error.type` set to `invalid_request_error` and a message naming the
limit, even for streaming requests.

| Resource | Default maximum | Runtime ceiling | Scope |
| --- | ---: | ---: | --- |
| Normalized tools, including namespace members (`max_tools`) | 512 | 1,024 | All tool declarations |
| Combined compact JSON for normalized tools and JSON response specification (`max_declaration_bytes`) | 2,097,152 bytes (2 MiB) | 4,194,304 bytes (4 MiB) | All tool declarations and response schema |
| JSON values across tool parameter and response schemas (`max_declaration_nodes`) | 65,536 | 131,072 | All tool declarations and response schema |
| Combined compact JSON for strict tool parameter schemas and JSON response specification | 524,288 bytes (512 KiB) | Fixed | Strict tools and response schema |
| JSON values across strict tool parameter and response schemas, including unused definitions and literal data | 16,384 | Fixed | Strict tools and response schema |
| Members of any object or array, including properties, enum values and union branches | 1,024 | Fixed | All tool declarations and response schema |
| JSON depth, counting the root as one, and depth through local references | 64 | Fixed | Depth on all schemas; reference depth on constrained schemas |
| Schema expansion work per request | 65,536 units | Fixed | Strict tools and response schema |
| UTF-8 bytes per pattern and explicit repetition bound | 4,096 each | Fixed | Strict tools and response schema |

Deployments can tune `max_tools`, `max_declaration_bytes`, and
`max_declaration_nodes` at runtime under `generation.schema_limits` via
[runtime configuration](../operations/runtime-configuration.md). Non-strict
tool parameters enter prompt rendering only and do not compile local JSON
Schema validators or grammar constraints, so they do not consume the constrained
byte, value, expansion or pattern budgets.

Reuse local JSON pointers for shared definitions. Recursive trees and lists
can refer back through an object member or array item. A cycle that stays
on the same input value, such as a union referring directly to itself,
is rejected. The sampler also checks for a finite result.

Expansion accounts for source values, repeated uses of referenced schemas
and intersections of unions. Each recursive back edge costs one unit.
For `oneOf`, each pair of constant or enum sets costs one unit per 64
candidate comparisons, rounded up. This includes shared required
discriminators. Empty sets contribute zero comparisons. Direct comparisons
between explicitly disjoint single types are skipped. The local sampler
projection indexes large sets of literals and required names for overlap
checks. Admission still charges the full candidate count because engine
compilation can compare the pairs individually. Schema numbers must
convert to finite binary64 values.
The pattern check examines `pattern` and `patternProperties` keys at schema
positions. It limits numeric group references to 4,096 and rejects
ambiguous nested repeats such as `(a+)+` and `(aa+)+`, repeated
prefix alternatives such as `(a|aa)+`, and patterns expanding beyond 65,536
units. Literal examples and property names do not act as schema keywords.

The DeepSeek V4.1 tool plan must also fit the value and depth limits with
its enclosing object, tool entries and flags. Constraint record framing
uses part of the byte allowance. These checks estimate compilation work.
An accepted schema still needs to satisfy the selected sampler's vocabulary
and runtime compilation budget.

## String lengths in structured responses

For DeepSeek V4.1, a strict JSON response schema can specify `minLength` and
`maxLength` on strings, including nested fields and local definitions. Bounds
count Unicode code points after JSON decoding. For example,
`{"type":"string","minLength":2}` accepts `"海鱼"` and rejects `"海"`.

The sampler enforces the structural schema and any filtered literal choices.
For free text, Keel checks the complete JSON against the original schema before
publishing the answer. With an active length bound, SSE reasoning can stream
immediately, while the JSON content arrives together after validation. A
completed answer outside the bounds fails with the parser diagnostic
`response_schema_violation`. A token limit can still return a partial answer.
This applies to response schemas when the tool plan is inactive. Strict tool
parameters use the separate tool schema vocabulary.

## Request correlation

Each final response includes `X-Request-Id`, a gateway-generated string
of 32 lowercase hexadecimal digits. Keep it when reporting a failed or slow
request. It identifies one HTTP exchange across preprocessing and generation,
including requests rejected before the router receives a job. A client header
with this name cannot choose or override the gateway ID and is omitted from
access logs. CORS responses expose `X-Request-Id` to the browser.

`HttpConfig.trust_traceparent` defaults to false. Behind an ingress that
replaces incoming trace headers, enabling it links the start record to a
single valid version 00 W3C `traceparent` via `parent_trace_id` and
`parent_span_id`. Invalid, duplicate and all-zero identifiers are ignored.
The gateway retains its own request ID and sampling policy.

See [request observation](../components/gateway.md#request-observation)
for timing boundaries and terminal outcomes.

## Routing headers

The standard generation handler matches routing header names case-insensitively
and uses the first matching value. When exposing the service to untrusted
clients, authenticate callers at a trusted ingress and replace client-supplied
routing headers there. The default handler accepts these values directly.

| Default name | Value and fallback |
| --- | --- |
| `X-Keel-Tier` | Trimmed tier name. Empty or absent selects the configured default tier. |
| `X-Keel-Priority` | Signed 32-bit decimal integer. Invalid or absent values select zero. |
| `X-Keel-Tenant` | Nonempty trimmed bytes override the physical salt derived from the body. Tier admission and dynamic worker selection ignore this header. |
| `X-Keel-Bill-Salt` | Single case-insensitive header supplying an explicit 128-bit billing identity (`0x`/`0X`-prefixed hex, 32-digit hex, or decimal `u128` after trimming). Absent produces `Missing`; duplicate headers or malformed values produce `Invalid` rather than falling back to a default. |

Replace untrusted routing and billing identity headers at ingress.

## Responses and failures

Check the HTTP status and `Content-Type` before parsing the body. An error before
the first response frame returns JSON even for a streaming request. Chat and
Responses use `error.message`, `error.type`, `error.param` and `error.code`.
Messages and token counting use `type: "error"` with `error.type` and `error.message`.

| HTTP status | Typical cause |
| --- | --- |
| 400 | Invalid input or insufficient context space |
| 404, 405 | Unknown path or model, or unsupported method |
| 408, 413, 431 | Read timeout, body too large, or headers too large |
| 429 | Gateway concurrency limit |
| 500, 502 | Internal error or failed upstream response |
| 503, 504 | Unavailable route, resource pressure, or upstream timeout |

A gateway with a saturated [cancellation backlog](../components/gateway.md#cancellation-and-backpressure)
returns HTTP 503 before submitting another job to that router. On surfaces
that expose error codes this condition is named `router_cancel_backlog`.

Once the stream starts, check for error events and the
[terminal event for the selected protocol](../concepts/streaming.md#wire-formats).
A closed connection alone cannot confirm successful generation.

See [Gateway](../components/gateway.md) for transport limits and
[HTTP integration tests](../../crates/keel-gateway/tests/gateway.rs) for examples.
