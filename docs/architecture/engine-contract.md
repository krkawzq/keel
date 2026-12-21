# Engine integration contract

**Status — implemented contract.** The [IPC tables](../protocols/engine-ipc.md),
[negotiation rules](../protocols/capability-negotiation.md) and [extension layouts](../protocols/engine-extensions.md)
define the local protocol. Both sides use version 1 and require an exact
schema digest. Deploy matching builds together. Support for an optional route
requires matching endpoint receipts and a working mover. The native vLLM adapter
advertises private generation. The mock connector exercises leased handoff.
Hardware acceptance is a separate check for each deployment.

## Decisions

An engine exposes **one scheduler owner per session**. A request engine owns
iteration and batching. A step engine accepts work planned by Keel. Both
consume the same prepared token stream and generation policy. Both feed the
same output validator. A request engine can serve a complete generation
without reporting any KV layout.

Decide **who assigns logical blocks**, **who backs the memory**, and **who can
move a pinned range** separately. A block event can improve placement. Only a
lease can authorize a copy. Only a decoder that can restore the entire
continuation can take over generation. These distinctions allow P/D with an
engine scheduler and allow a step executor with no network transport.

Use the local coordinator, Unix control socket and shared rings for both
drivers. Keep the existing cluster link and Fabric boundaries. A native
scheduler, including a service reached through another RPC library, sits
behind the coordinator. The router never speaks backend-specific RPC or
interprets model records. No new public HTTP surface is required.

- [Runtime boundary](#runtime-boundary)
- [Negotiation and readiness](#negotiation-and-readiness)
- [Local wire contract](#local-wire-contract)
- [Generation and continuation](#generation-and-continuation)
- [Request execution](#request-execution)
- [Step execution](#step-execution)
- [Artifacts and components](#artifacts-and-components)
- [Memory planning and registration](#memory-planning-and-registration)
- [Placement and cache visibility](#placement-and-cache-visibility)
- [Transfer and handoff](#transfer-and-handoff)
- [Failure and recovery](#failure-and-recovery)
- [Implementation and acceptance](#implementation-and-acceptance)

## Runtime boundary

Keep a single owner for mutable replica state on the node reactor. Put the
following object-safe interface in `keel-engine`. Types here specify behavior,
with Rust signatures abbreviated for clarity.

```rust
trait ReplicaRuntime {
    fn registration(&self) -> &Registration;
    fn snapshot(&self) -> RuntimeSnapshot;
    fn wait_fd(&self) -> BorrowedFd<'_>;
    fn next_deadline(&self) -> Option<Instant>;
    fn try_accept(&mut self, command: Command) -> Result<(), Rejected>;
    fn poll(&mut self, budget: PollBudget, out: &mut Vec<Notice>) -> PollState;
}
```

- `Command` covers admission, cancel, stream feedback, resource grant or
  denial, transfer result, tuning, drain and shutdown. Admission includes a
  common request, output handle, authorized role, identity and a tagged
  resource grant. Local use supplies a local grant provider. A rejection
  returns ownership to the caller with `Busy`, `Unsupported`, `Invalid` or
  `Lost`. An accepted command has exactly one owner even while IPC is full.
- `Notice` carries progress, growth requests, sealed ranges, load results,
  cache observations, handoff readiness, terminal outcome, retirement and
  lifecycle changes. A request's outcome closes publication. Retirement
  separately certifies drained references and permits returning resources.
  A lost session can produce an outcome before it is safe to retire.
- `PollBudget` bounds records, bytes and elapsed work. `PollState` reports
  ready-again, waiting or stopped. Aggregate engine, component, transfer and
  recovery wakeups behind a stable descriptor. Rearm before sleeping. Never
  wait for Python, a control reply or a GPU event on the reactor. Keep
  cancellation and drain capacity available under admission pressure.
- `RuntimeSnapshot` exposes readiness, pressure, concurrent reservations,
  queue tokens, service measurements and optional step metrics. Keep missing
  values distinct from zero. Reject unsupported tuning at application time.

`NodeMaster` owns the runtime, stream initialization, cluster messages,
region catalog and transfer coordinator. The router owns placement, resource
authorization and accounting. It sees a typed registration projection and
notices over Link. Put shared wire data in the protocol and scheduling crates
without introducing an engine dependency into the router.

Inside `keel-engine`, share a request ledger (IDs, deadlines, output epochs,
usage and terminal disposition), a session driver, component lifetimes and a
transfer coordinator. `RequestReplica` owns a native request map and credits.
`StepReplica` owns the slot table, page grants, batch planner, submission
journal and ordered completion queue. Keep `BatchPolicy` as the planning
extension point. The planner reads a view and proposes work. Only the
submission journal commits scheduling changes. Separate device recovery from
request replay. No dynamic dispatch is needed per token or page.

## Negotiation and readiness

Follow [capability negotiation](../protocols/capability-negotiation.md) for legal execution, backing, movement and role combinations. Only the activated registration is eligible for placement.

## Local wire contract

Maintain one machine-readable schema in `keel-engine-protocol` for the
core layouts, opcodes, limits and enums. Generate the [C declarations](../../crates/keel-engine-protocol/include/keel_engine_ipc.h),
Rust constants and Python layout constants from it. Check generated files
against the schema in CI. Hash the canonical schema bytes with SHA-256,
independently of the build ID. Model schemas are negotiated separately.
Codecs may be hand optimized. Golden vectors must exercise the actual
[IPC codec](../../crates/keel-engine-protocol/src/ipc/codec.rs), the Python
SDK (`python/keel_engine/ipc/codec.py`), and the vLLM overlay's pure
(`engines/vllm/keel/ipc/codec.py`) and compiled
(`engines/vllm/keel/ipc/_fast_ipc.c`) codecs independently.

### IDs and ordering

| Key | Scope and rule |
| --- | --- |
| `session_id` | Fresh 128-bit nonce per connection, bound implicitly to its private rings. Never rebind an old ring to a new process. |
| `rpc_id` | Nonzero increasing u64 per control initiator. Replies echo it. Independent of inference IDs. |
| `attempt` | Cluster request ID, dispatch generation and output epoch. Include replica incarnation and role generation on cluster commands. P and D use distinct grants for the same attempt. |
| `stream_id` | Nonzero u64, local mapping to one attempt and role, never reused within a session. |
| `ticket` | Increasing u64 for one step, auxiliary task or transfer command. Store the family, expected result shape, pins and attempt in the journal. |
| `slot_ref` | Slot index and acquisition generation, both u32. Delayed results cannot modify a reacquired slot. |
| `grant` | Owner incarnation, resource ID, generation, attempt, rights and range. A raw pointer, slot index or event hash grants no rights. |

Use checked counters. Drain before wrap. Keep cluster IDs out of per-row
records where the journal already provides the mapping. A duplicate command
from Link returns the recorded disposition for the same identity and body.
Conflicting reuse is an error. Retain dispositions through acknowledgment or
incarnation retirement. Bound outstanding entries and backpressure producers.

Use the [control header](../protocols/engine-ipc.md#control-frames),
[shared rings](../protocols/engine-ipc.md#shared-rings), [ring tags](../protocols/engine-ipc.md#ring-tags)
and [extension registry](../protocols/engine-extensions.md#record-framing).

## Generation and continuation

The [generation specification](../protocols/engine-ipc.md#step-and-generation-records)
and [generation records](../protocols/engine-extensions.md#generation) apply to both drivers.

The model adapter resolves portable options into scoped records at admission. Keep parser initialization, tool publication, textual stop matching
and HTTP framing in [Keel streaming](../concepts/streaming.md). Engines
return token IDs. A sampled stop ID counts once and remains in the internal
token log. Apply EOS, explicit stop, then length precedence at the first
terminal token. No trailing tokens or scores. Adapters must reproduce the
requested semantics or decline the job before publication.

### State at a cut

Define the transferable state independently of memory layout. Let `P` be
prompt length, `g` the number of retained generated tokens, `C` the next KV
write position and `R` the end of the protected shared prefix. Ranges are
half-open. `C` is an execution cursor. `g` counts accepted generation,
including a pending next input. Neither counts client frames.

| Cut | C | g | Pending input |
| --- | --- | --- | --- |
| Before any prompt work | 0 | 0 | None |
| Restoring a prefix | Replay start, possibly below R | 0 | Prompt slice starting at C |
| After sampling the first token | P | 1 | First token |
| After ordinary or verified generation | P + g − 1 | g > 0 | Last retained sample |
| Retry retaining zero tokens | Recomputed safe prompt replay start | 0 | Prompt suffix |

`Continuation` carries the attempt, P, g, C, R, original budget, optional
pending token and score, effective seed, RNG algorithm and draw state,
generation-policy digest, complete snapshot references and required model
records. Also carry a reference to the retained token history or a complete
portable sampler snapshot. History contains the pending token exactly once.
A KV snapshot covers positions below C. Model lookback must say whether it
ends at C or includes the pending input. Never infer this from padding.

Restore all mandatory kinds at the same cut. Rebuild penalty counts, grammar
and reasoning state from the retained history or load equivalent state.
Random draws can depend on rejected proposals. A seed and output count alone
do not prove deterministic continuation. Require a compatible RNG checkpoint
or a specified counter-based mapping. If state is unavailable, exclude that
handoff or retry path. Prefix reuse never imports another request's sampler.

The ledger exclusively appends accepted tokens and scores to `Output`.
Track produced, validator-retained and externally committed boundaries.
On parser retry require the next epoch and a cut inside the retained,
unpublished suffix or at its start. Fence old submissions, drain outstanding
users and seals, discard drafts, reset timing and derive the retry seed once
with `retry_seed`. Restore the retained tokens without publishing them again.
Use private pages for any rewritten sealed range, including the last full
prompt page at `g = 0`. If rollback exceeds available state, replay from a
valid earlier cut into private storage. If no exact path exists, return the
validation error. Client-visible events can never be retracted.

## Request execution

`RequestStart` carries a stream ID, attempt, role, adapter ID, authorized cache
scope, token IDs or slice, artifact spans, generation spec, optional
continuation and transfer reservation, priority, remaining time budget and
initial output credit. Model identity is fixed by the activated registration. Convert relative deadlines to local
monotonic time on receipt. Do not compare monotonic timestamps across hosts.
One stream represents one generated sequence. Reject fan-out sampling unless
the caller has expanded it into independently accounted streams.

| Message | Receiver obligation |
| --- | --- |
| `RequestDecision(stream, accepted or error)` | Exactly once. Rejection releases input references, produces no delta or end and guarantees no engine work survives. Acceptance means the adapter owns the request. |
| `RequestDelta(stream, sequence, first_index, tokens, scores, prompt_progress, cached_tokens?)` | Start sequence at zero and increment by one. Require a nonempty contiguous range starting at the prior retained count, within credit and budget. |
| `Credit(stream, cumulative_tokens, cumulative_bytes)` | Increase absolute send limits after downstream capacity is available. Duplicate limits have no effect. Count serialized delta bytes, including scores. |
| `RequestCancel(stream, reason)` | Idempotently stop generation. Handle arrival before the decision. Absorb a cancel after retirement for an already issued stream. |
| `RequestEnd(stream, next_sequence, final_count, outcome, usage, cut?)` | Exactly once after acceptance, including abort and errors. All deltas precede it. For Produce, carry the first sample in the cut only. Release stream input pins. Explicit transfer grants survive independently. |

A start held locally can be removed without publishing. After publication,
keep the identity until rejection, end or a session fence. A cancel racing a
finish suppresses further user publication once cancellation wins the
ledger transition. Continue draining and validating prior data. End does not
need output credits. On exhausted credits stop pulling native output only
when upstream memory is bounded. Otherwise cap the adapter backlog and abort
that stream on overload. Return credit according to available stream and
egress capacity, independent of parser flush thresholds. Reserve room for a
maximum delta to avoid startup deadlock.

Generate emits from index zero. Consume starts after the supplied retained
history. A request backend may implement retry by cancelling and draining
the prior stream and starting a new stream with an exact continuation.
Concatenating output to the prompt can change grammar, penalties and RNG.
Expose `resume = none` if exact restoration is unavailable. Admission must
then reject required retry or explicitly select a zero-retry policy before
creating the stream.

### Native vLLM binding

Implement a separate request adapter in the engine integration layer. Feed
`AsyncLLM.generate` prepared token IDs with explicit sampling parameters,
one sequence, delta output and backend detokenization disabled. Give each
local stream a unique native ID and use `abort` on cancellation. Validate
that the pinned build returns the requested stop token IDs, score ordering,
finish reasons and cached-token counts. Normalize any terminal payload into
a final delta followed by End. Do not parse text back into token IDs.

Start its declared capability set from proven operations. Ordinary
`generate` does not establish a transferable cut. Exposing Produce requires
a stop-after-prefill hook and retained source state. Consume requires native
block reservation, load completion and exact resume before scheduling. The
connector's `update_state_after_alloc`, `start_load_kv`, `wait_for_layer_load`,
`request_finished`, `get_finished` and load error reporting are the
integration sites to verify. `register_kv_caches` alone proves none of
these. If an engine cannot isolate tenant cache namespaces, disable native
cross-request reuse or restrict the replica to an authorized scope.

## Step execution

Retain a compact operation array, fixed member descriptors, contiguous token
storage and sliced extensions. Use a single `StepSubmit(ticket, ops, step?)`
and `StepDone(ticket, op_status, results)`. Require operations or a step.
A step has a mode, concrete shape, logical members and physical row budget.
Each member has a slot reference, action, input source, start position,
token range or predecessor, maximum output, speculative width, protected
prefix end and extension slice. Padded rows are inert for writes, RNG and
output. Return one result per logical member in original order, including
faults. Echo slot generation and report committed position, output,
accepted proposal count, scores, finish or fault.

| Operation | State transition |
| --- | --- |
| Acquire | Bind a free slot generation to a stream and generation spec. Initialize counters and private state. |
| MapPages | Replace a checked contiguous logical range for one kind with authorized fixed page indices (`FixedPages`) or byte-arena spans (`ByteArenaSpans`, each with offset, capacity and length), plus access rights. Validate the region generation, entry count, page or span bounds and access rights. |
| Restore | Atomically set the cut, all named snapshot references and generation state. A rewind uses the same operation. Drop stale mappings beyond the new extent as specified by the replacement map. |
| Save | Bind all required destination state slots to one exact position after preceding writes. Return a complete snapshot receipt. |
| Release | End use after dependent commands retire. Acknowledge all rank and device readers before recycling the slot. |

Prevalidate framing and dependencies before mutations. Execute operations
in order, then the step. Return failed operation indices and mark dependent
operations and members skipped. An isolatable validation error leaves the
affected operation unapplied. Prior successful operations stand. Invalidate
the affected slot if execution may have partially written it. Never publish
its tentative pages. A TP divergence, uncertain write to shared storage or
unisolatable collective failure fences the session. Rank workers must agree
on the active rows before entering collectives.

### Planning and pipelining

- Prefill consumes an explicit prompt slice and advances C by its length.
  Only the last chunk may sample. Decode consumes a pending sample. Mixed
  uses explicit per-member actions, including a one-token prompt suffix.
  Keep weighted prefill, decode reservation and adaptive width policy in
  [local scheduling](../../crates/keel-engine/src/sched.rs).
- Distinguish ordinary decode, fused verification internal to one decode,
  and split Draft/Verify. A request backend can keep its whole algorithm
  private. For step execution declare width limits, uniform versus
  per-member width, row cost, result limit and scratch requirements.
  A split Draft creates provisional state without advancing C, g or the
  stream. Verify consumes that exact proposal. Host-visible proposals are
  required only for components that read them.
- For width K reserve the full writable span and verify work of K + 1 rows
  before submitting a split round. Reserve the declared worst case for
  fused work. Enforce remaining context, output budget, shape and page
  bounds. Reduce width or use ordinary decode when necessary. A successful
  nonterminal decode or verify emitting n tokens advances C and g by n.
  Stop inside a group clamps output, scores, private state and writes to
  the accepted cut. No rejected or padded KV can be sealed.
- A chained input names `(slot_ref, producer_ticket, result_kind)`. Accept
  only a live earlier producer on that slot and epoch. Declare maximum
  depth and whether the engine can resolve the actual predecessor cursor
  on device. For a variable-length predecessor, use a dependent position
  and reserve its upper bound, or wait for completion. Never predict the
  accepted count. A stopped or failed predecessor suppresses side effects
  in dependents, each of which still returns a terminal disposition.
- Track confirmed C separately from the reserved upper bound. Journal
  operations, growth, speculative flags, accounting deltas and component
  pins before enqueue. Commit once at ring publication. On full, invalid
  shape or component deferral, restore the prior plan state and release
  provisional pins. A published ticket must drain even if its output epoch
  closes. Operations-only saves, restores and releases also require Done.

## Artifacts and components

A buffer is storage, an artifact is immutable content, and a task is work.
Register a buffer once with owner, generation, purpose, byte length and
permitted access. Every slice names the buffer generation, offset and
length. Use sealed-size memfds for shared staging. For writable producers
require an exclusive range lease, then publish immutable input until the
last reader completes. If a device copy is asynchronous, host return does
not end the lease.

`AuxSubmit(ticket, task_schema, input_slices, output_grants, artifact_keys,
dependencies, metadata)` supports staging, encoding, lookup and eviction.
`AuxDone` returns a status for each item, resulting handles, valid ranges
and reader release. `AuxCancel` is best effort and still requires Done.
Dependencies must refer to earlier work. Negotiate independent execution
and maximum concurrency. A serialized engine schedules auxiliary work
between text steps. The node waits for Ready before using an artifact in a
text member. Independent completion order does not imply concurrent GPU
execution.

Artifact keys include the authorized sharing scope, content digest, input
format, preprocessing transform, encoder weights and precision. Descriptors
declare modality, dtype, dimensions, strides, encoding and bounded metadata.
Validate byte ranges, shape products and format restrictions before access.
A standard span maps a member-relative token range to an artifact row range.
For an image covering [100,180) and a chunk [128,160), reference 32 rows
from offset 28. A different mapping requires a registered span codec.

Deduplicate concurrent preparations by key, with separate waiter references.
Cancel the task only when no remaining consumer needs it. Eviction waits for
all task and text pins. Reset invalidates cached device handles. Reserve
bounded queue time for text and auxiliary work separately. A busy image
encoder must not block unrelated text.

Keep [component hooks](../../crates/keel-engine/src/component.rs) for
node-local work, including FD readiness and deadlines. Declare required
records, per-plan memory, slot dependencies and host-draft needs before
Select. Preserve submission, rollback, completion, sequence-end and reset
callbacks. A component can gather from the host and supply its own staging
references. Worker-side lookup can consume the draft on device when
negotiated. Size staging from actual queue depth and worst-case rows. Vision
uses an RGB8 format descriptor and explicit encode task. Advertise independent
Vision only when the coordinator and every rank can overlap it safely.

## Memory planning and registration

Use the [physical allocation and preparation rules](../protocols/capability-negotiation.md#memory-planning-and-registration) for each device.

## Placement and cache visibility

Registration, resource snapshots and dispatch distinguish the following authorities.

| Registration | Router reservation | Node admission |
| --- | --- | --- |
| Private | Request permit and queue charge | Whole generation with bounded native capacity |
| Leased | Request permit and separately tracked transfer grants | Native generation, produce or consume with engine-issued pins |
| Managed | Request permit and workspace lease | Page tables, load tickets, private slots, growth and seal authority |

A permit protects one attempt's concurrency and service charge. It has no
page rights. `Start` consumes a reserved permit. On definite rejection undo
the reservation once. On ambiguous delivery query or fence the owner
before redispatch. A terminal outcome ends service accounting. Track any
pinned transfer inventory until retirement. Resolve local admission and
external admission using the same rules. Never recycle a router grant
through the local cache.

Route by model and tokenizer identity, authorized tier, required features,
context, available permits, deadline and legal execution edges. A Generate
edge needs no partner, transfer domain or Mixed mode. For a split route
check both endpoints and destination capacity before choosing P. Apply
the same predicate during registration, scheduling, rebalancing, early
binding, queued handoff and final dispatch. Update the [QoS planner](../../crates/keel-qos/src/qos/policy.rs),
node groups and simulator. Whole-request replicas contribute local capacity
without appearing as remote decoders. Expose unavailable step metrics as
absent. Never enforce a step-level SLA using an advisory native priority.

Pressure samples carry incarnation, sequence, measurement interval, active
and queued requests, token pressure, optional free blocks and throttle
state. Discard stale samples. Router reservations cap concurrency even if
a sample predates dispatch. Native admission is authoritative. Bound busy
retries by deadline and backoff, with no retry after ambiguous publication.

### Three independent compatibility checks

1. **Locality** requires a reproducible key namespace. Use the existing
   [prefix chain](../../crates/keel-scheduling/src/prefix.rs) with an
   authenticated physical sharing scope, numerical prefix identity, block
   length, token IDs, artifact digests and spans. Include adapters and
   transforms affecting KV. Resolve sharing policy at the router. Keep
   billing and history keys independent.
2. **Copy** also requires live grants, a mutually supported route and a
   complete correspondence of semantic parts, precision, packing, page
   boundaries, rank shards and coverage. Slot-major to layer-major is valid
   when the same parts can be copied with verified offsets. Different
   sharding or conversion needs an explicitly implemented transform.
   This design provides no implicit resharding.
3. **Continuation** additionally requires a matching handoff fingerprint,
   all state kinds, generation semantics, RNG and constraint restoration
   and agreement on first-token ownership. A native connector must attest
   to equivalent compatibility for its opaque data. Cross-driver transfer
   is legal only when the same checks pass.

Separate model eligibility from `PreprocessedJob.cache_domain`. Carry a
key-space identity with every precomputed key vector. Reuse the vector only
for a matching domain. For another authorized domain derive keys from
tokens and spans once per job and domain, or route cold if reuse is optional.
A private engine does not require fabricated keys. Keep the actual cache
scope on the job through native admission.

### Cache observations

`CacheEvent` contains feed incarnation, sequence, scope, group, medium,
key space and Store, Remove or Reset. Store includes the parent key, depth
and complete block keys. Require a contiguous chain and coverage of all
mandatory groups before predicting a hit. A native hash without a proven
translation stays in its native namespace. Never guess identity from token
IDs alone. For vLLM, map `BlockStored`, `BlockRemoved` and
`AllBlocksCleared` including group, adapter, extra keys and locality.

Keep this bounded soft index separate from the authoritative page
directory. On a gap, overflow or restart discard affected hints. Request
a consistent snapshot at a sequence watermark and replay subsequent events.
If snapshots are unsupported, reset to empty and learn only complete chains
from a new ordered feed. Expire stale entries. A hit prediction grants
neither a pin nor a usage credit. Report predicted locality, physical
reuse, replayed rows, newly computed rows and billing history separately.
Unknown native measurements stay unknown.

## Transfer and handoff

Use one transaction for a prefix copy, P/D, host store or host load.
The router assigns a unique `TransferId` for an attempt, source and
destination incarnations and direction. Bind it to the grants as they
arrive and to exactly one manifest digest at finalization. Each authorized range
names a kind and part, logical interval, rank mapping, byte bounds and
source/destination generations. A native connector substitutes a bounded
opaque handle with the same lifetime and completion obligations.

| Transition | Required evidence |
| --- | --- |
| Reserve | Router authorizes the transaction. Source pins immutable readable ranges. Destination reserves exclusive unpublished targets. An engine scheduler must affirm both holds locally. |
| Ready | Every producer rank orders its writes before transfer reads. Validate the complete manifest, overlap, scope and deadline. A sender can decline a stale prediction before any copy. |
| Copy | A single designated mover submits each range and holds both grants. Track completion by range and rank. Retry delivery of receipts without replaying successful copies. |
| Import | Wait for transport completion and receiver device visibility. The destination validates the manifest, related shared loads and all required state. It acknowledges an installed, still unpublished cut. |
| Commit | The destination records one local decision under an exclusive router grant and may begin using the cut. The router publishes directory changes after validating the receipt. |
| Retire | Release source pins after successful import and no remaining readers. Transfer destination ownership to the active request or cache. Persist the final disposition through peer acknowledgment. |
| Abort | Stop new copies and generation, suppress publication, drain submitted work, invalidate partial targets and release only proven-idle ranges. Quarantine any uncertain range. |

For managed grants the router issues page leases and the node resolves
them to regions. For leased grants send ReserveRead and ReserveWrite to
the allocating engines. Bind their returned handles to the router's
authorization before copy. A timeout requests revocation, never permission
to recycle memory. Explicitly order GPU producers, network completion and
consumer streams through supported events or synchronization. A host
enqueue acknowledgment is insufficient. Require a connector-specific
drain or revoke proof on failure. Do not let a native connector and Fabric
write the same range.

For a leased endpoint each local `TransferCommand` carries a fresh ticket,
transfer ID, operation, relevant grant generations, the `manifest_digest`
(with `has_manifest`), transfer ranges and an optional opaque handle.
ReserveRead returns source pins and producer readiness. ReserveWrite
returns exclusive targets. Execute starts native movement only on the
designated mover. Import validates destination visibility and installs the
cut without making it runnable. Activate consumes the imported grant.
Release and Abort complete only after all readers and writers drain.
Each command returns one `TransferResult` echoing its ticket and transfer
identity. Duplicate operations with new tickets return the recorded result.
The node performs these transitions locally for managed resources.

### P/D sequence

P samples once at the prompt boundary. It freezes a cut carrying the first
token, score, generation state, usage, full-page coverage, partial tail and
private snapshots. P never streams that sample on a split route. D owns
publication after commit. Supply the retained token to D's sampler once,
publish it once, and consume it as the first decode input. If it already
terminates generation, complete through the output owner without a decode
step. Keep sufficient replay state until validator feedback. A local
Generate route keeps the same ledger and needs no transfer.

```text
Router           P node and engine             D node and engine
  |-- Produce ------->|                             |
  |-- ReserveWrite -------------------------------->|
  |<--------------------------- destination grant --|
  |-- Authorize ----->|                             |
  |-- Exclusive activation grant ------------------>|
  |                   |-- ready ranges + final cut ->|
  |<-- source ready --|                             |
  |                   |               import + commit|-- output
  |<----------------------- Activated(manifest) ----|
  |-- Retire -------->|                             |
```

The router grants exactly one destination the right to activate the
attempt before final transfer. This keeps a router round trip off the
first-token path. Node-to-node control may deliver the cut directly or
through the router. D joins the grant, matching producer proof, successful
import, live stream and uncancelled attempt in any arrival order. Serialize
commit against cancellation on D. An uncertain Activate result fences D.
The router matches source readiness and Activated by manifest before
retirement. Buffer dependent seals and finish reports until that match.
Retry lost receipts by ID. Once the grant is issued, redispatch requires
proof of nonactivation, revocation and drained writes. If authority is lost
during router recovery, fence the old incarnation and fail unresolved
requests. Do not assume a durable consensus log exists.

- **Early binding.** A lead trigger estimates readiness. Reserve D and
  copy only already immutable full pages under incremental range grants.
  Each increment has a distinct index and digest. Finalize with one
  manifest covering all increments, D-local hits, shared loads, remaining
  pages, partial tail and snapshots. Verify exact coverage without
  overlapping writers. Buffer early messages only within the matching
  transaction and deadline. Late binding cannot race a second dispatch.
- **Queued handoff.** Keep a pinned source cut while waiting for D.
  A destination pull follows the same transaction. If offloading, first
  commit to a host grant containing every required private range and pins
  for all remaining sealed pages. Only then retire P. Host to D is a new
  transfer with the same cut. Enforce queue deadlines, host byte limits
  and cleanup on cancellation.
- **Prefix and tiering.** Only completed pages with all required boundary
  state may be sealed in chain order. Preserve shared ticket waiters
  independently of the original requesting sequence. A leased engine may
  expose a durable copy only after successful import into a managed tier.
  Never persist a native pointer or session-scoped schema ID. A failed
  optional prefix lookup can fall back to cold computation after rollback.
  A failed mandatory handoff terminates the attempt.
- **Cross-driver example.** A native P with internal memory and only a
  native connector cannot feed a Fabric-only step D. An exported P can do
  so if it pins the correct parts, transfers the partial tail and every
  required private state, and D accepts the continuation. Equal model
  names and byte sizes are insufficient.

For P = 257, a first sample A and an output budget of four, D installs
`(C=257, g=1, pending=A)`. A width-two verify accepting one proposal B
and returning correction C′ yields `(C=259, g=3, pending=C′)`. The
ledger contains A, B, C′. A retry retaining only A installs the first cut
with a new epoch and retry seed. The next output begins at index one.
No part of the trace charges the first token twice.

## Failure and recovery

Track session health, execution progress, transfer progress and publication
independently. Health replies cannot extend a stalled ticket. Maintain the
oldest deadline per family and the end-to-end request deadline. Use a
structured failure with domain, code, scope, retryability, mutation status
and bounded detail. Return a safe error to the client. Preserve internal
rank, operation, stream, ticket and transfer diagnostics without dumping
prompts, handles or model payloads.

| Trigger | Action |
| --- | --- |
| Invalid request or unsupported required feature | Reject before dispatch, or return an explicit native rejection before output. Never silently drop a required constraint. |
| Cancellation, parser stop or exhausted deadline | Close the publication gate first. Withdraw unpublished work, cancel native tasks, suppress old results and drain references. Settle permits and usage once. |
| Pressure or failed growth | Back off only affected work. Local owners can preempt for replay. External leases require router approval. Bound growth retries and fail impossible contexts. |
| Ring corruption, coordinator loss or rank disagreement | Stop admission, apply complete validated results already received before Lost, fail unresolved work and fence the process group and transfer resources. |
| Ambiguous remote completion | Retain grants and quarantine affected memory until transfer drain or proven peer fencing. A dead coordinator alone cannot prove network quiescence. |
| Graceful drain | Reject new admissions, continue feedback and existing transfers, wait for retirement, detach buffers and regions, then shut down. Escalate deadline expiry to fencing. |

On replacement follow the [recovery worker](../../crates/keel-engine/src/replica/recovery.rs)
boundary. Require confirmed exit of every process with mapping access,
transport quiescence and no quarantined region before rebinding. For
independently connected peers without such proof, retire the old resources
without reuse. Issue a fresh session, invalidate all native hints, handles,
drafts, artifacts and pending callbacks, then re-register.

Only node-owned managed memory supports reattachment. Require immutable
identity, layout, rank UUIDs, previous shape policy and an explicit
read-only preservation guarantee from first bind through failed or
successful preparation on every rank. Check the existing allocation and
remaining private headroom separately. The new free-memory sample already
excludes retained KV. Do not size it again. Reject incomplete evidence,
restore component bindings and confirm health before reopening. Retain
only independently verified sealed pages. Private sequence state must be
rebuilt. Imported engine-owned regions are invalid after owner loss even
when the node still holds a mapping.

Expose bounded metrics for admission rejection, native queue occupancy,
credits, per-family oldest pending age, ring retries, actual shape and
eager fallback, allocated and reserved bytes, prediction versus reuse,
transfer route and bytes, import latency, quarantine, retry waste and
retirement lag. Distinguish generated tokens, validated tokens and client
delivery. Use request IDs in traces only.

## Implementation and acceptance

Each row identifies an implementation boundary and the evidence required to certify it.

| Work package | Required changes | Exit evidence |
| --- | --- | --- |
| Types and codecs | `keel-engine-protocol` including client, slave, control, ring, extension codec and C header. Python IPC modules, compiled fast-path and shared-memory helpers where needed. | C size and offset assertions, shared positive and negative byte fixtures, pure and compiled Python parity, schema mismatch before FD exchange. |
| Session and storage | `keel-engine` session, pool, layout, catalog, mover and recovery. `keel-cuda` sizing, `keel-transport` registration. Python engine base, coordinator, TP proxy, worker and model preparation. | CPU allocation model, descriptor lifecycle, rollback at every rank and bind point, validated receipts and measured device headroom. |
| Common runtime and execution | Extract ledger and step journal. Implement both runtime drivers, mock request and step backends, typed component and output paths. Update `ReplicaSource`, local builders and `keel-engine-mock`. | Same scripted token, score, usage and terminal trace through both drivers. Independent cancellation and epoch isolation under backpressure. |
| Placement and transfers | Update `keel-scheduling`, `keel-router` IDs, wire, admission and cluster state, `keel-node` configuration, groups, master and runtime, `keel-pages`, QoS, monitoring and simulation consumers. | Mixed fleet with private Generate, managed steps and leased handoff. No fake workspace, invalid transfer edge, duplicate grant release or leaked permit. |
| Model and native adapters | Update preprocessing, custom launchers, model adapters, serving codec, Vision, Python slot state, dummy, model engine, workspace, graph preparation and sampling paths. Add native request adapter and explicit connector hooks. | Model adapter behavior verified on the custom runner. Separate native generation, cache feed and transfer evidence for each advertised capability. |

### Required test cases

1. **Wire.** Split headers and FD markers across reads, unexpected FDs,
   truncated control data, delayed probe replies, mutation timeout, invalid
   TLVs, duplicate IDs, wrap padding and full rings in both directions.
   Count descriptors and pins after each failure. Exercise direct rank,
   in-process rank zero and subprocess fanout including raw pipelined paths.
2. **Execution.** Interleave two streams, cancel before acceptance and
   after a delta, race End with cancel, exhaust credits, close the output
   epoch and inject stale slot completions. Exercise a one-row prompt in
   Mixed, masked padding, fused and split speculation, partial acceptance,
   stop inside verification, failed predecessor, operations-only tickets,
   component deferral and out-of-order auxiliary completion.
3. **Memory.** Compare binary search to exhaustive enumeration for small
   geometries. Cover mismatched rank capacities, shared UUIDs, multiple
   parts, nondefault granularity, explicit oversubscription, arithmetic
   overflow and late preparation failure. Use sentinels on reattach,
   including failed capture. Verify all rank, catalog and transport cleanup.
4. **Cache and P/D.** Replay dropped and reordered events, reset, stale
   scope, same tokens with distinct artifacts, untranslatable native hashes
   and multi-group partial hits. Inject failure at each transfer transition,
   duplicate commit, stale grant, cancel during DMA, lost import receipt,
   early commit, shared-load owner cancellation and host staging exhaustion.
   Verify exactly one output owner and no reuse before the last reader.
5. **Continuity.** Compare uninterrupted execution with local replay,
   early push, queued pull and host staging at aligned and partial pages.
   Include zero and nonzero retry cuts, first-token EOS, budget one,
   grammar and thinking boundaries, penalties, seeded sampling, scores,
   tool output and media crossing a chunk boundary. Check state and KV
   contents as well as output. Compare stochastic traces only under the
   same declared RNG semantics.
6. **Hardware.** Exercise actual rank-local mappings, CUDA stream ordering,
   graph coverage, peak memory and cross-host transfer with the required
   backing and directness. Measure first-token latency, inter-token gaps,
   throughput, per-shape capture misses, copy bytes and CPU overhead against
   the same workload and hardware. Record configuration and deviations.
   No speedup or absence of OOM follows from the interface alone.

Use the [testing guide](../development/testing.md) for existing Rust mock,
Python dummy, HTTP through P/D, stream, router and transport checks. Add
the new cases to those suites and to the engine's Python test suite.
Confirm which paths ran. A skipped Python test, dry run, host loopback or
mocked connector cannot certify a real model, device transfer or cross-host
RDMA path.
