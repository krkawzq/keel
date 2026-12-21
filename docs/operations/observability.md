# Request diagnostics and data flow

The gateway returns a 32-digit hexadecimal `X-Request-Id` for each
HTTP exchange. Use it for all inspection. Client-supplied `X-Request-Id`
headers do not override this value. The internal numeric `ReqId`
only exists after registration and can recur across router restarts.

## Follow one request

1. Capture the public ID from response headers, including on a rejected
   request. For uploads or streams in progress, start with the live list.
2. Find that ID in **Requests** in the [console](monitoring.md) or query
   the master from the command line. For a stream that ended with HTTP 200,
   inspect the terminal event, outcome, error stage and bytes written.
3. Trace worker preparation, placement attempts and execution events. A
   delayed cleanup after the HTTP response can be normal. Look for a
   lease, permit or transfer still awaiting a matching acknowledgment.
4. Check recorder and exporter health when a report is missing. Compare
   process instance IDs and clock skew before inferring ordering.

```sh
bin=./target/debug/keel-deepseek-v41-serve
"$bin" admin requests --active --stalled-for 3s
"$bin" admin request "$REQUEST_ID" --limit 500
"$bin" admin incidents --limit 20
"$bin" admin observability
"$bin" admin metrics
```

See the [CLI](../reference/cli.md#request-diagnostics) for temporary
filters and [administration API](../reference/admin-api.md#observability)
for the wire format. Use `--source history` for older data after configuring
[master storage](../reference/history.md). A query for recent data stays
in memory even during a database outage.

## What each process measures

| Evidence | Authority |
| --- | --- |
| HTTP status, visible output, socket waits, terminal outcome | [Gateway exchange](../components/gateway.md#request-observation) |
| Normalize, media planning, render, tokenize, assembly | Preprocessing worker. Tokenization includes queue and cache waits after render. Interrupted work reports its last stage. |
| Admission, quota, actual dispatch, retries, cache credit, releases | [Router](../components/router.md) |
| Handoff, transfer, terminal and retirement | [Node](../components/node.md) |
| Ticket time, first sample, generated tokens, speculative work | Host-side replica. A ticket may serve many sequences. |
| Event loop, pool, session and copy health | [Runtime](../components/runtime.md) and [transport](../components/transport.md) |

The HTTP owner writes a terminal record without waiting for resource release.
Look up `node.generation_ended` and `router.terminal` for physical execution
and accounting. Handoff and execution can overlap. Durations use a local
monotonic clock. The timeline uses Unix timestamps in microseconds from
each process, so cross-host clock skew can reorder events.

For [output validation](../concepts/streaming.md#publication-and-retries),
`stream.parse_rejected` records the output epoch and the number of token
IDs accepted before a rejection. `at_finish` distinguishes final validation
from rejection during a token push. A retry may still succeed.
`stream.failed` identifies a terminal failure and includes a bounded
`parser_code` category alongside `error_code`. The stream retains the parser's
`OutputParser::diagnostic_codes()` vocabulary at creation. Use a fixed set
of at most 32 labels of 1–48 lowercase ASCII letters, digits or underscores.
Undeclared codes outside the shared tool and checkpoint categories map to
`other`. A failure to obtain the optional vocabulary leaves only the
shared categories enabled. The same category follows the terminal feedback to the node. The record includes the replica when its stream or decode
is present and the lease when the decode is active. Check both the HTTP
status and the terminal outcome for failures after the first frame.

## Diagnostic summaries

The recorder joins stage records by the public request ID. A stage may arrive
after the HTTP terminal. The compact in-memory summary accepts late updates
while retained. Keep the original event timeline for multiple execution
attempts and output epochs. A missing field means there was no matching
observation. Never substitute a zero duration for a missing measurement.

- Compare `predicted_prefill_rows` with `prefill_rows` and
  `predicted_prefill_us` with `prefill_ticket_us`. A member waits for
  the entire batch. Use `prefill_peak_batch_size = 1` to isolate
  single-member timing and stratify by `prefill_chunks` and restore cursor.
  `prefill_kv_load_us` excludes Decode loads and resets on redispatch.
  `kv_load_us` still totals all recorded loads. The proposal's
  `predicted_gather_rate` identifies the selected estimate (`none`,
  `shared`, `local` or `general`). Actual sources can change at admission.

- Compare `last_engine_progress_us`, `last_generated_token_us`,
  `last_parser_progress_us`, `last_publish_us`, `last_visible_write_us`
  and `last_socket_progress_us`. These are observed Unix timestamps.
  Engine heartbeats require completed work and have a ten-second cadence.
  Parser and sink progress can be coalesced over two seconds and gateway
  progress over one. The sink clock tracks publication to the encoder.
  A nonzero `pending_output_bytes` describes the node's outbound Link queue.
  Compare it with socket waits and `output_tail_us` at the gateway.
- A `visible_output_stalled` incident can fire after the first visible write
  while generation or parsing continues. It uses `stalled_request_ms`
  independently of general `request_stalled` detection. A control frame
  does not renew the visible clock. Check `hold_reason`, `parsed_tokens`
  and `withheld_tokens` for pending validation. A `no_delta` hold means the
  parser consumed input without producing a new event, for example while
  waiting for an ambiguous JSON value. The token count spans consecutive
  silent batches. A parser event need not be visible to the client.
  No alert cancels work.
- Each parse rejection reports a bounded parser category, phase, retry
  eligibility and remaining budget. `retry_cost_us` measures the wait to
  the next parser result after a retryable rejection. `retry_requests`
  counts affected summaries, `retries` counts retry requests to the engine,
  and `recovered` counts successful HTTP completions with a retry.
  Divide recovered by affected requests for the recovery rate.
  `discarded_tokens` counts engine rewind work.
- Inspect `qos.proposal` alongside `router.dispatched`. A proposal is
  advisory. Up to 64 candidates can be recorded on the first sampled
  evaluation of a queue visit. `wait_*_us` accumulates observed router
  blocker intervals. `prefill_ticket_us` sums host submission-to-completion
  times of tickets containing this request. `prefill_wait_us` sums positive
  gaps between them. `prefill_max_service_gap_us` is the longest such
  gap. `prefill_first_service_wait_us` starts at load readiness, while
  `prefill_first_submit_us` includes loading. Tickets can overlap. `prefill_residual_us` subtracts
  the proposed Prefill cost from ticket time. Compare only paired samples.
  This measures host prediction error and includes batching effects.
  `handoff_wall_us` is present for ordered readiness and receipt observations.
  Cross-host drift can affect it. Other durations include KV loading,
  Vision, Decode preparation, first sample and generation TPOT.
- `node.kv_move` reports planned fabric payload bytes and elapsed time by
  ticket and kind. Custom operations can have additional transport costs.
  Compare `physical_hit_tokens` with prompt tokens from rows with a physical
  receipt. Selected Frontier reads and successful hits have separate counts.
  Compare generation rate, [socket delivery](../reference/metrics.md#gateway-delivery)
  and completed output throughput separately.

The [reports](../reference/admin-api.md#request-evidence-and-reports) use
one-minute event-time buckets for observed minutes in a rolling day.
HTTP completions, router token totals and retries enter their own event
minutes. Idle or missing minutes may be absent. The first and current
minutes may be partial. TTFT P95 is an upper bound from power-of-two
microsecond buckets, capped by the observed maximum. Retained cohort
reports instead use HTTP completion time, so delayed reports and window
edges can change totals. Revisions refer to the master at request start.
`KEEL_BUILD_REVISION` is set at compile time by the release builder.
An optional compile-time `KEEL_MODEL_REVISION` must contain a non-sensitive
build label. Omit it when weights can change independently of the build.

## Deployment

[keel-observability](../../crates/keel-observability/src/lib.rs) owns the
process recorder, metrics, event filters and in-memory history. The CLI and
`Recording::Service` install the configured recorder. A second enabled
installation returns an error. [Embedded services](../development/adding-a-model.md#embed-a-service)
default to `Recording::Host`. In this mode they emit to any existing recorder,
skip service-managed history, telemetry listeners, forwarding and exporters,
and leave recorder query and mutation endpoints off the master admin server.
A library application can install a shared recorder using
`keel_observability::start` and retain its guard until all services have joined.
Serve HTTP independently of the consumer. Keep custom export callbacks
bounded and enqueue their work without blocking. The guard's drain is
time-limited.

A node or standalone gateway batches events over
[Link](../protocols/telemetry.md). The master receives them together with
local observations, exposes query and configuration interfaces and owns
all database access. A custom deployment can implement
`keel_history::Backend` and override `Deployment::history_backend`.
External database names, credentials and queries stay out of node assignments.
Recorder threads prefer spare blocking CPUs in a pinned process. In a
managed topology they can share the host worker allocation to keep JSON
serialization away from the control loop.
A library-embedded standalone router (`Serving::standalone`) has no admin
listener. The all-in-one launcher keeps compact recent context for incidents
and writes access and sampled records directly to its asynchronous console
pipeline.

The master can send HTTP/JSON spans to a private OTLP traces endpoint.
`keel-serving` enables the [OTLP exporter](../../crates/keel-telemetry/src/otlp.rs)
through the `otlp` feature of `keel-telemetry`.
Each terminal request is a root span. Stage spans share its trace ID.
A measured duration defines a span interval. Other events mark points in
time. A trusted incoming trace provides a link on the start event.
Selection is deterministic by request ID. A warning or slow terminal can be
exported even when its earlier spans were unsampled. This is a best-effort
diagnostic stream. Collector failure cannot stop inference.

Use the [deployment examples](../../deploy/observability/README.md) for
Prometheus rules, an importable Grafana dashboard and a collector configuration.

## Data bounds and failures

The application records typed fields. Do not add prompt text, token IDs,
generated text, reasoning, tools, arbitrary headers, error strings, cache
keys, billing identifiers or secrets. Keep task, model, tier and node names
non-sensitive. The management ports expose internal operational information
and require a trusted network or authenticated proxy.

- Producers offer events to a bounded FIFO with [reserved capacity for
  higher-priority traffic](../protocols/telemetry.md#recorder-admission-under-load).
  A completely saturated queue can drop any record.
- The writer handles JSON, remote forwarding and registry maintenance off
  the reactor. A separate output thread handles stderr and file rotation.
  Its queue allows 2,048 batches and 32 MiB of charged records.
  Export queues have independent bounds. Check `dropped`, `output_dropped`, `writer_errors`,
  `evicted`, forwarding metrics and history statistics separately.
- The in-memory budget is a record charge estimate, separate from process
  queues, allocator overhead and the fixed ring of up to 1,440 minute buckets.
  Active snapshots and incidents each get one eighth, packed HTTP summaries
  three eighths and recent events one quarter. The five independent
  journals share one sixteenth equally. The last sixteenth protects an
  additional set of exceptional summaries for detail lookups by ID. It
  includes retries, stalls and unsuccessful or slow exchanges. List and
  aggregate queries use the main summary window. Summary retention stops at
  `history_capacity`. Size for a 30-minute target by multiplying peak
  terminal rate by 1,800 and measured bytes per summary, then allow headroom
  for the byte budget and record count. Confirm the oldest timestamp under
  load. For longer windows use [durable history](../reference/history.md).
  The status `retention` object reports usage and ordinary evictions separately
  from active snapshot loss. `loss` distinguishes output byte and channel
  limits, dropped terminals and incidents, last loss time and cumulative
  serialization/file, console and flush times. Loss categories can overlap. Only
  reported progress can update a snapshot. A stale entry with no further
  reports expires after the larger of one hour or twice the stall threshold.
- Optional per-step and parser detail is gated before construction.
  Emitted detail outside the export sample stays in a local flight recorder. An incident
  promotes up to 64 matching records from the recent window. An overloaded
  or unavailable worker may leave gaps. Registry eviction, process crashes
  and retries that outlive the bounded local ID index can also leave gaps.
  No observation is used as evidence that a lease can be freed.
- A stalled request is a diagnostic signal. The collector samples active
  entries every five seconds. It issues one alert per clock per idle period and at
  most 32 alerts per pass. It never cancels the request.
