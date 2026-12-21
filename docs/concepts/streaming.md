# Streaming output

A generation can produce several tokens in one engine step. A single token can
also contribute only part of a UTF-8 character or a control sequence. Keel
therefore tracks generation, parsing, protocol encoding and HTTP delivery at
different boundaries.

## From tokens to events

[`NodeMaster`](../../crates/keel-node/src/master.rs) holds a shared `StreamTable`
for requests on the node. Each request has a [stream slot](../../crates/keel-stream/src/slot.rs)
with its own token log, epoch and parser state. The producer appends IDs and
optional log probabilities. A worker claims the slot to parse a batch. The
claim serializes parsing for one request while other requests can run in
parallel.

| Configuration | Token threshold | Flush interval | First token immediate | Retry budget |
| --- | ---: | ---: | --- | ---: |
| [Stream library `fast` tier](../../crates/keel-stream/src/lib.rs) | 3 tokens | 8 ms | Yes | 2 |
| [Stream library `standard` / default](../../crates/keel-stream/src/lib.rs) | 4 tokens | 15 ms | Yes | 2 |
| [Shared serving launcher (`fast` / `standard`)](../../crates/keel-serving/src/serving/mod.rs) | 3 / 4 tokens | 8 / 15 ms | Yes | 1 |

The serving launchers enable tier-aware stream flushing by default (`fast` uses
3 tokens / 8 ms; other tiers use 4 tokens / 15 ms). Runtime `NodeTuning` can
override `stream_min_tokens`, `stream_flush_ms`, `first_token_immediate`, and
`stream_max_retries`, remaining authoritative over tier defaults. With
tier-aware flushing enabled, `NodeMasterConfig::tier_stream_configs` supplies
per-tier `min_tokens` and `flush` overrides (unless overridden via
`NodeTuning`); `first_token_immediate` stays on the base `stream_config` and
`max_retries` follows the request's retry budget.

With `first_token_immediate` enabled, the slot schedules pending tokens
without a batching delay until the parser publishes its first events. It
can take several tokens to complete a character, validate a tool fragment
or resolve a stop prefix. The response encoder can also hide reasoning.

An attached replica can claim the initial parse directly on append.
The parser still runs on its worker lane while the node polls other replicas.
Tokens buffered before attachment follow the stream table's scheduling path.

After publication the slot schedules a batch when the threshold is reached
or the flush interval expires with tokens pending. The interval starts at
slot creation and resets after each parse. A finish marker always triggers
parsing. The worker takes all pending tokens, so frame size and cadence
vary. For example, a 30 ms interval can combine two 15 ms steps. If a
step takes 35 ms, its tokens can already be due when they arrive.

The stream table queues scheduling hints under one lock. Only the first
hint in an empty queue wakes the owner. The owner swaps out the whole
queue under that lock, so a producer racing the drain either joins the
current batch or triggers the next wake. A worker that receives more
tokens during a parse schedules another turn or signals the owner to
arm the next deadline.

## Publication and retries

The [model parser](../../crates/keel-render/src/output.rs) emits reasoning,
content and tool events. The output specification carries the initial
state and parse policy to the decode node. With `starts_in_tool_calls`
the prompt already contains the group opener. Parsing starts at the first
invocation, with no synthetic content or second opener.

When appending to a buffered text event, a parser must preserve the
existing prefix. If the old byte length no longer identifies a UTF-8
boundary, the stream reports an internal `stream_checkpoint` error.

A model adapter can combine constrained decoding with `ParsePolicy::Compat`
by default. Malformed model output is recovered in place without retry or
stream interruption. The slot drains parser diagnostics after each batch and
on finish. It emits `stream.parse_recovered` with the request ID,
`output_epoch`, `recovery_code` and a positive `count`. A code outside
the parser's bounded vocabulary is reported as `other`.
`ParsePolicy::Strict` retains validation failures for conformance testing.

Publication mode determines when the client can observe a call.

- **Incremental** is the default. The parser emits a start, argument deltas
  and an end. Only a closed call has a complete payload.
- **Atomic** withholds a tool group until it closes. Other
  content preceding the group can still be published.

The render factory respects explicitly atomic output. With tools enabled,
it also selects atomic publication for retryable buffered responses and
for Strict parsing with a whole-object validator. Compat can stream
argument fragments before whole-call checks run. A later
failure cannot retract those fragments. Wait for successful termination,
then check the tool name, permissions and arguments before execution.

For parsers that reject a continuation, the retry path tracks the current position and a
snapshot at the committed boundary. An invalid, recoverable continuation
restores that snapshot and sends `Retry` with a new epoch and the token position
where regeneration should begin. The owner can discard work after that
position. Previously published events remain valid. Appends for an older epoch
are rejected. The retry allowance applies across the request.

`OutputParser::may_retry` defaults to true. A parser that handles all
recoverable errors locally can return false for the entire request. The
worker then skips the rollback copy and its token history. Atomic publication
still waits for the parser to release the group. A parser that opts out and
returns an error terminates the request.

Internal parser failures bypass regeneration. A producer that has released
the request cannot service another retry. A pending retry then resolves to the
original error. Aborting the slot skips unparsed input. See the
[stream tests](../../crates/keel-stream/tests/stream.rs) for cancellation and
producer-release races.

## Stop strings and token scores

The [stop matcher](../../crates/keel-render/src/stop.rs) examines consecutive
content fragments. It holds a suffix that could begin a stop string. A match
releases only the text before it. A non-content event or ordinary end flushes
an unmatched suffix. Reasoning and tool payloads remain outside this matching
scope.

The stop position is the token boundary where the parser can observe the
match. It can follow the token containing the last matching character.
[Score tracking](../../crates/keel-stream/src/parse.rs) follows visible content
through held fragments, stop removal and retries. A missing source count
means the output lacks an exact token mapping. Do not count SSE frames as
generated tokens.

For a split UTF-8 character, the chosen score entry carries the text
completed by that decoder step. A leading fragment can have an empty
`token`. Each entry retains its own exact vocabulary `bytes`. Alternatives
without decoder context show only complete UTF-8 runs. Use the bytes for
lossless reconstruction. On a silent push, a parser that cannot emit the
held bytes as future content can return false from
`may_emit_held_content`. This releases parser-held scores while preserving
scores for the stop matcher's pending content.

## Generated and visible counts

Each internal `EncodedChunk` carries the parser's cumulative
`generated_tokens` separately from the optional visible token delta
`output_tokens`. [SSE extensions](../components/gateway.md#application-sse-metadata)
can read both values. Only aligned text contributes to visible throughput.
The final chunk closes the application response. A terminal SSE error preserves
the cumulative count of the last published frame and contributes no visible
tokens. The receiver can retire immediately after accepting the final chunk.

## Wire formats

[`ResponseEncoder`](../../crates/keel-response/src/encoder.rs) consumes ordered
events and the original request envelope. In buffered mode it assembles one
JSON response. In streaming mode the first frame commits the HTTP status and
content type, and later frames carry protocol-specific events.
Chat chunks and Responses deltas serialize borrowed fields directly into
the frame buffer. Responses also retains text and scores for the completed
output item.

Each tool call has a unique index within the response. Only an open index
can accept a delta or an end event. A normal end of sequence or a stop
requires all calls to close. A length limit can leave a partial call,
even if its argument text forms a valid JSON object. Check terminal status
before using any arguments.

Chat uses the call index directly. Messages numbers content blocks and
Responses numbers output items, including any visible text or reasoning.
Messages streams function arguments as JSON fragments. For a custom tool
it collects the raw input until the call closes or reaches its length limit,
then sends an object directly or wraps other input as `{"raw": ...}`.
The Messages encoder and the incremental JSON parser accept up to 256
nested containers in a complete tool input, including its outer object.

| Surface | Output | Normal termination |
| --- | --- | --- |
| Chat Completions | `data:` chunks with deltas and indexed tool calls | Finish reason and `data: [DONE]` |
| Messages | Named message and content-block events | `message_stop` |
| Responses | Named output-item and content events | `response.completed` or `response.incomplete` |

Check the payload for errors even when HTTP returned 200. A midstream Chat
error can precede `[DONE]`. Messages can emit `error`. Responses can emit
`response.failed` from the encoder or `error` from the gateway. The
[gateway](../components/gateway.md#cancellation-and-backpressure) handles slow
readers and disconnects independently of parser retries.

## Moving an output writer

The [gateway hooks](../../crates/keel-gateway/src/ingress/writer.rs) and
[node bridge](../../crates/keel-node/src/stream_bridge.rs) support opt-in
handover. The embedding owner must coordinate the engine cut, authorization
and checkpoint transport. Ordinary requests still use `RESPONSE_STREAM`.

The engine cut counts all retained tokens, including the pending parser
queue. `hold_output` checks that extent against the output epoch and returns
the committed publication position even when telemetry is disabled.
Appends and producer finishes are fenced until thaw or retirement. Owner
cancellation remains available. Keep the retry epoch separate from the
writer epoch and the gateway's accepted frame sequence.

Suspension preserves incomplete UTF-8 bytes, parser and stop cursors,
held scores, retry state, outstanding tokens and the encoder's open items.
A committed parser needs only one exported cursor. A distinct retry
boundary also carries the rollback cursor and the unvalidated suffix.
Restoring resumes those cursors directly. Replaying a frame suffix never
feeds its tokens through the parser. With the same token batches and
timestamps, the resumed writer produces identical frames. Different timer
or batching decisions can change delta boundaries.

ByteLevel decoders share a lazy identity digest across clones of the same
vocabulary and role mapping. The first portable operation scans decodable
IDs in ascending order. Subsequent identity checks take constant time.
Keep custom role functions stable and clone a pristine decoder for each
request. Pending UTF-8 bytes belong to the individual decoder.

For a fixed tokenizer, committed plain text adds no history to the stream
checkpoint. Buffered output, unfinished arguments, Responses items and
unacknowledged frames can grow with retained data. The byte and structural
limits below apply to the serialized representation, including escaping.

1. Register the request and call `enable_movable` before the initial open.
   Bind the executor address, Link session and owner epoch. Supply a Router
   address for cancellation on writer failure. Keep the HTTP cancellation
   guard armed across the entire handover.
2. Stop production and apply any outstanding Retry. On the sole frame
   consumer, call `begin_seal` with the transmitted sequence and retained
   suffix. A busy parser or queued Retry requires another owner turn.
   Keep the old sender alive and outside normal cancellation handling.
   Send `SEAL_WRITER` on the same normal-priority session after the prefix.
   Only a matching receipt permits export. An ambiguous disconnect fails
   the move. The gateway counts accepted overflow and buffered bytes in A.
3. Transfer [OutputCheckpoint](../../crates/keel-response/src/handover.rs)
   through a length-limited channel. Reject lengths over 32 MiB before
   allocating a buffer. Use `to_bytes` and `from_bytes`. Each parser payload
   is limited to 8 MiB. Each JSON layer allows at most 127 nested containers
   and 1,048,576 opening delimiters and commas combined outside strings.
   Oversized output stays on its source if preflight fails.
4. Rebuild with `PreparedWriter::from_factory` and the original model,
   OutputInit and stops. After owner commit, call `authorize_writer` for a
   newer epoch and open `ATTACH_WRITER` with A and A+1. Verify the gateway
   session before accepting `WRITER_ATTACHED`. Drive `AttachedWriter::flush`
   on wakes, Link writable events and while `needs_poll` is true. Its private
   queue orders replay before fresh frames. Retire failed slots on the owner.

Only Router-confirmed pauses may extend the upstream timer. Call
`mark_writer_paused` and `clear_writer_paused` within a cumulative 30-second
allowance per response. Client deadlines, write timeouts and overflow limits
stay in effect. A live writer retains up to 1,048,576 frame digests. The
gateway keeps up to 4,096 terminal receipts for at most 60 seconds. An
expired or evicted receipt cannot authorize a replacement.
