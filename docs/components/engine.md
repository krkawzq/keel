# Engine and replica

The node owns one [ReplicaRuntime](../../crates/keel-engine/src/runtime.rs) per endpoint. RequestReplica forwards whole sequences to the engine scheduler. StepReplica delegates slot assignment, page tables and batch planning to the node. Both feed a common output ledger and separate terminal accounting from retirement.

A request driver alternates inbound and outbound work when only one
record fits in a turn. It rejects request starts larger than the command
ring before taking ownership. Feedback must match the request and its
current attempt. A retry must fit the command ring and reserve queue
bytes for the prompt and continuation before changing the output epoch.
An oversized retry returns `Invalid`. Temporary queue pressure returns
`Busy`. Either rejection leaves the original stream intact. A lost driver stops watching the failed engine descriptor
while retaining unconfirmed resources for fencing.

A terminal notice ends output. A request can retire once transfers that
reference its stream or explicit reservation have released their grants.
Other requests on the same replica can still have active transfers.

For managed step execution, a handoff queues a deferred slot release.
The runtime tracks the producer attempt and the physical slot generation
until the matching release succeeds and the sideband is idle. Unrelated
text steps can continue. A release fault requires fencing the session.
The directory and the node retain their own copy and lease fences.

## Execution across engine members

The [Step collective](../../crates/keel-engine-protocol/src/distributed.rs)
is available to engines that coordinate one replica across several processes.
The local scheduler keeps a single IPC session with member zero. Each remote
member connects to the coordinator's TCP rendezvous address. Use a trusted,
isolated network. The group digest checks deployment agreement and provides
no peer authentication or encryption.

`DistributedConfig` identifies a group by name, epoch and member count.
Allocate a new nonzero epoch for every new group and a distinct IP and port
per live group. Member indices run from zero to `members - 1`. The coordinator
waits for every index and verifies the group identity and core schema digest.
Missing members time out together. Stale, duplicate and partial joins cannot
satisfy the readiness barrier.

Run `StepCoordinator::execute` outside the routing and node event loops. Each
collective broadcasts one encoded `StepSubmit` with optional engine context.
Members use `run_step_member` to compute and return their own payloads. The
engine defines the context, result format and reduction. The coordinator
checks a monotonically increasing sequence and the submission ticket, then
reduces replies in member order. A frame holds at most 64 MiB of payload.
The group shares a single deadline for the submission. Idle members can wait
between steps without consuming that budget.

Keep reductions private until the entire call succeeds. A failed submission
after dispatch closes all peer connections. Use `StepAbort::cancel` to
interrupt blocked network I/O during teardown. A disconnected peer can
still be executing its callback. Keep any external memory grants pinned
until the backend has established a separate execution fence. Callbacks
must bound their own work and release references before returning. A normal
shutdown sends an explicit end marker through `StepCoordinator::finish`.

The [CPU reference engine](../../crates/keel-engine-mock/src/distributed.rs)
accepts `--member-json` with the fields `rendezvous`, `group`, `epoch`,
`member`, `members` and `timeout_ms`. Only member zero consumes the inherited
engine descriptor. A bounded worker runs one collective at a time while the
IPC loop continues to service control requests. Ordinary prefill and decode
sequences are partitioned across remote members for rolling KV signature
updates. The coordinator commits these results, samples tokens and owns
physical KV pages. It computes page-group snapshots, speculative actions and
steps with newly restored state locally. Single-member mock sessions omit `--member-json` and use the
local execution path without opening a TCP connection (`--member-json`
requires `members` in `2..=4096`).

Run `cargo test -p keel-engine-mock --test scenario distributed` for process
loss, stalled peers and equivalence with a local mixed batch. These tests use
CPU processes on loopback. Cross-host connectivity, GPU collectives and
distributed device memory require separate backend validation.

Managed and leased engines use the same wire pool ID for a KV kind across
ranks and mapping generations. `KvPool::engine_pool_id` computes the kind
number plus one. This conversion alone does not establish a binding.
Workspace allocation must supply one region per declared kind.

## Opening a session

[EngineSession](../../crates/keel-engine/src/session.rs) binds the selected backing and publishes a registration after [preparation and activation](../protocols/capability-negotiation.md). Internal storage has no node workspace. Leased exports retain the engine allocator. Managed storage delegates allocation to the step scheduler.

A managed replica has two paths to admission.

| Path | Entry points | Resource owner |
| --- | --- | --- |
| Local | `submit`, `prefill`, `resume` | The replica's `CacheControl` implementation grants pages, selects sources, and releases leases. |
| Router-managed | `submit_admitted` | The router supplies an `ExternalAdmit` with a lease, pages, private state, and load dependencies. The replica reports events to the node. |

Both paths validate private state and prepare transfers before entering
[sequence activation](../../crates/keel-engine/src/replica/admission.rs).
The granting side owns reservations and rollback. The KV pool and replica
must use the same layout registry. Migrate a cold replacement to the node's
registry with `rebind_layouts` before publishing it and while it is idle. Once a copy has started,
activation keeps the slots pinned until completion or a confirmed fence.
Synchronous and deferred loads use the same transition into prefill or
decode. A handoff delivers the first sample only after the destination
has all mandatory state. A failed optional read can discard its staged
restore operations and replan against the surviving immutable pages.

### Extending a batch policy

Implement [BatchPolicy](../../crates/keel-engine/src/sched.rs) to choose
runnable members. Supply replay constraints when registering the replica so
that placement and admission can estimate the same work. Keep physical page
ownership in the grant. The replay cursor may be smaller than the protected
prefix, including zero.

For local admission, `required_boundary` selects the kinds needed to use a
hit and `boundary_grant` reserves the periodic or final snapshots. For
router admission, the router owns both decisions. For either source,
`resume` receives the actual sequence view and a nonzero prefix-only cut.
It may run again during fallback. Keep this decision free of side effects.
The replica offers only snapshots at the exact selected cut.

| Action | Effect |
| --- | --- |
| `AllSnapshots` | Load all offered kinds at the boundary. This is the default when snapshots are available. |
| `Snapshot(kind)` | Load one offered kind. An unavailable selection falls back to fresh replay. |
| `Truncate` | Use `PrefixHit::without_snapshot`, which can require a longer replay. This is the default without snapshots. |
| `Fresh` | Replay from zero with the original page write fence. |

An explicitly restored checkpoint or a producer-to-consumer handoff defines
its own state requirements and bypasses this hook. When adding a policy,
exercise the action on both local and router grants and check the submitted
slot operations, committed position and write fence together.

### Admission order

Local admission examines up to eight blocked candidates in FIFO order.
One younger request that fits may pass the blocked prefix. Each request
it passes then retains its place until it can acquire pages, fails or
is cancelled. This bounds the delay a stream of small requests can impose
on a large prompt. Router-managed admission uses the
[router's sweep](router.md#polling-and-backpressure).

A prefix load may include transfers the replica owns and transfers shared with other requests. The latter complete via `notify_shared_load`. Handoff data has a separate dependency. A sequence cannot begin decoding until the required prefix and handoff transfers have both completed.

#### Chunked streaming prefix restore

When an owned prefix load exceeds `ChunkedRestoreConfig::threshold_pages` (default `512` distinct logical pages; `0` disables), both local and router-managed admissions plan the full transfer set up front via [`Layouts::plan_chunked`](../../crates/keel-engine/src/transfer.rs) against one consistent topology snapshot and partition copies in ascending logical-page order into bounded waves (default `wave_pages = 256`). All components belonging to the same logical page stay in the same wave, and non-page copies attach to the final wave.

* **Bounded concurrency and pacing.** At most `max_inflight_waves` waves run concurrently per loading sequence (default `2`) and at most `max_replica_inflight_waves` chunked waves run across the replica (default `4`, round-robin across concurrent loaders). Optional `max_bytes_per_sec` adds a replica-side token bucket whose refill deadline feeds `Replica::next_deadline`.
* **QoS priority protection.** Chunked prefix waves use `wave_priority` (default `Priority::Normal`) so urgent short gathers and P/D handoffs (`Priority::Expedited`) preempt bulk cold restores and GPU copies stay off the high-priority CUDA stream. When a wave reads from a cold tier (`File` or `Host`) while Decode sequences are actively running (`Phase::Running`), `decode_active_priority` (default `Some(Priority::Background)`) demotes newly launched waves so `keel-transport` `QosConfig` limiters protect online Decode TPOT. Multi-wave loaders with queued waves do not stall ready peers in `prefill_coalesce_ms` or the decode coalesce window.
* **Causal consistency and safe cancellation.** `Replica::prefix_loaded_watermark` advances strictly across contiguous completed waves, and `SetPageTable` installation is deferred until every wave completes cleanly so the engine never observes an unloaded physical page. Hitting the load timeout, failing any wave, or cancelling a private (unshared) chunked restore immediately drops all unsubmitted waves (avoiding wasted storage or host I/O), cancels in-flight wave tickets, and drains active DMA before releasing slots or leases so partial loads never publish unloaded pages or violate `protected_r` / frontier restore invariants. Cancelling a shared prefix producer (a local cache load ticket or an external load with a shared directory ticket) marks the sequence cancelled while allowing its shared prefix waves to complete and publish `ok = true` so peer waiters are not failed, then releases the producer's slot immediately after publication. Early `Notice::KvLoaded` decoupling also publishes completed owned prefix loads immediately while the producer is still awaiting cold schema compilation.

The shared ticket reports the prefix transfer outcome even when the producer's
schema compilation or another private dependency fails in the same poll.

Configure defaults per replica with `Replica::set_chunked_restore_config` / `ReplicaBuilder::chunked_restore` (or node-wide via `NodeMaster::set_chunked_restore_config`) and inspect counters via `Replica::chunked_restore_stats`.

Each replica retains up to 4,096 shared-load completions for 60 seconds in completion
order. Both admission and the node's prepared decode path consult this history through
the replica. `Replica::shared_load_result` returns the outcome of a recent ticket or
`None` for an unknown or expired ticket. Rebinding the replica to router-assigned global regions with
`Replica::rebind_global_regions` clears the history; `rebind_layouts` does
not.

`Replica::set_load_timeout` controls the load watchdog. The default is 60 seconds and zero
disables it. The node uses `Replica::load_deadline` to apply the same interval to missing
shared-load notifications during decode preparation. It does not impose this deadline
on the producer's prefill computation. See [cancellation and memory reuse](../architecture/fault-tolerance.md#cancellation-and-memory-reuse).

Each replica-owned transfer keeps its own deadline from submission, even
when the consumer is cancelled or another shared dependency fails. A
prefix fill can still serve other consumers until its deadline. Expiry
requests cancellation and emits `engine.transfer_timeout`. While physical
completion is outstanding, `Replica::stalled()` blocks new admission and
`Replica::transfer_stalled_since()` reports the earliest outstanding
timeout or recovery cancellation. Unrelated active sequences can make
progress. The replica retains source and destination ownership until
the backend reports a terminal result. A handoff failure receipt waits
for all associated writers, including optional frontier copies.

## Progress and batching

Poll the replica when its `wait_fd()` becomes readable or its next deadline expires. `poll_budgeted` returns true when the caller must reschedule immediately. With a partial completion drain, the replica can progress transfers but defers new step assembly until it has caught up.

The replica compares component deadlines with the start of its last
component poll. A deadline reached between that poll and timer
registration requests another turn. After servicing an expired deadline,
a component must provide a new deadline for further timed work.

1. Service components and process engine completions. A request ID, a slot, and an output epoch together identify the work that may still affect a sequence.
2. Poll KV loads and satisfy active sequences' page growth before admitting queued work. `ReplicaConfig::default()` requests `grant_pages = 16` pages per extension (clamped to `logical_page_limit()`, falling back to the immediate deficit on local pool exhaustion) to minimize routine `NeedGrow` round-trips. An externally managed sequence emits `NeedGrow` and waits for `apply_grow`.
3. Ask [BatchPolicy](../../crates/keel-engine/src/sched.rs) to select an execution round and plan members. The default policy permits mixed batches and lookahead. Its fixed speculative width defaults to zero.
4. Apply component gates and build the operations, members, token spans, and extension records. Submit within the engine's queue and token limits.
5. Associate the ticket with its members and resources. Process asynchronous completion before releasing any buffer the engine can still read.

`committed` is the position the engine has confirmed. `upper` covers the largest possible advance of outstanding steps. Lookahead starts at `upper` to prevent two chunks from processing the same rows. A [verification step](../concepts/speculative-decoding.md) may commit fewer rows than reserved. Once no steps remain in flight, `upper` returns to `committed`.

When imported requests await their first turn, the default
`BatchPolicy::resumed_priority` indexes their IDs and the priority and
phase of each ready import. It defers peers in the same group and preserves the
order of retained requests, staged proposals and in-flight dependencies.
The indexes last for one scheduling pass.

All ready prompt sequences participate in a [rolling cost window](../concepts/quality-of-service.md#rolling-cost-windows).
The selected tier and member grants determine what can run in this step.

### Prefill submission and packing

While a Prefill or ChunkedPrefill ticket is outstanding, the replica
keeps processing arrivals and loads. By default it selects the next
prompt batch after completion, including consecutive chunks of one prompt.
A full ticket queue still permits reversible component lookups. Coalescing
holds these lookups until the window closes. A component can narrow the
refill budget through `ReplicaComponent::prefill_row_limit`. The policy receives
that limit in `BatchPolicy::plan_with_refill_limit`. Initial requests still
undergo normal component validation, including staging overflow errors.
For example, host Engram reserves one free staging slot for a prediction.
Reuse requires the same ordered requests, epochs, positions, tokens,
lookback and physical bindings exposed by `ComponentHost::active_slot`.
A discarded lookup keeps its slot until the host replies. A submitted
lookup keeps its slot through engine completion. A role change waits
for outstanding writers and drops unconsumed predictions. Neither a
prediction nor a discarded plan spends service credit.

After submission, an external lease can request missing pages up to one
additional prompt chunk from `upper`, bounded by the prompt and context.
One outstanding request per lease covers both lookahead and demand growth.
The caller correlates a reply with the outstanding RPC and lease. The
replica ignores grants without an outstanding external grow and stages
accepted mappings for the next member submission. When the
queue is full, completion wakes growth retries. Load deadlines remain active.
[Asynchronous constraints](constraints.md#drive-a-session)
can also overlap eligible Early chunks. The replica bounds speculative
constraint warmups by the negotiated active request limit. Compile waiters
share one copy of the constraint for deferred replay. Request and queue
indexes let cancellation remove a waiter and any orphaned payload without
scanning unrelated queued work. A full ring preserves the queue head.

### Host cursors during speculative generation

With lookahead, at least two queue entries and negotiated dependent Draft,
the default policy first chooses the peer width. Ready host cursors can
join a split Draft and its paired Verify at that width. Both physical
buckets must fit, including provisional KV rows. Each joining slot uses
its own retired anchor and rotates by slot on successful submission.
Its next Draft cannot depend on an outstanding Verify for the same slot.
Other members can chain behind that Verify. Pending masks stay out of
selection until the auxiliary completion matches the request, slot,
generation, epoch and committed position.

An indexed engine may limit sampling independently of the physical block.
A prepared host mask covers the anchor and every proposal that stays in
the same grammar self-loop. At the first possible exit the sampler draws
one final token under that mask. A cursor outside a loop therefore accepts
zero drafts and returns one token. The unused rows cannot advance the
committed position. An engine without this optimization must still verify
the complete proposal against exact masks. A host proposal already bound
to a mask publication cannot be replaced by a suffix hit. A partial
suffix hit also preserves a fused Decode ticket. A complete eligible hit
can proceed directly to Verify.

When a host cannot join because of the physical limits or a fused peer
wave, the policy gives ready hosts an independent Decode turn after four
submitted speculative waves under continuous eligibility. Scheduling
credit excludes rejected submissions. Waiting for pages, a new mask,
Prefill service or backpressure can increase wall time.

Without competing speculative peers, host cursors can Decode immediately
or speculate together in a self-loop. When fast and slow host loops compete,
the replica reserves the speculative wave for fast loops. A slow loop is one
whose latest successful mask preparation took at least 2 ms from enqueue
through receipt handling. This local hint does not change the checkpoint
cursor. Single-stream execution keeps the full proposal width when eligible
and the same asynchronous mask validation before the next turn.

### Prefill lookahead

A negotiated [Prefill depth marker](../protocols/engine-extensions.md#prefill-capabilities)
or an explicit `Replica::set_prefill_depth_two(true)` allows one queued
successor within the ticket limit. Same-sequence lookahead still requires
chunk support, compatible cursor handling and no pending boundary save.
The policy checks the actual allocated rows before queuing a nonfinal chunk.
On a Hybrid replica the gate excludes prompt candidates while allowing
running sequences to follow their Decode and speculative pipeline rules.

When idle, the replica can wait up to `prefill_coalesce_ms` (default 2)
for a different loading prompt, except when ready prefill tokens already reach
`min(4096, max_batch_tokens / 2)` (so an idle GPU launches high-utilization
waves immediately). While a depth-1 `Prefill` or `ChunkedPrefill` step is
already in flight (with depth-2 prefill enabled), the replica can safely wait up
to `prefill_coalesce_ms` to pack loading peers into the next wave. The first
eligible ready batch sets one deadline. New arrivals cannot extend it. Dispatch
resumes on expiry, when the last loader leaves, or when ready demand reaches the
Late limit or the smaller of `max_batch_tokens` and a positive `prefill_chunk`.
A zero chunk cap uses the batch budget. A zero window disables waiting.
Draining, independent operations, page pressure, running Decode and verification
bypass the wait. The gate precedes planning and component lookups.
Embedded callers can set `DefaultPolicy.prefill_coalesce_window` or
override it with `Replica::set_prefill_coalesce_window`.

For split-stage engines each chunk costs the intersection of its rows
with the negotiated Late tail. `max_prefill_late_rows = 2048` selects
automatic sizing. Zero disables the limit. Other values are fixed.
The first member can exceed a small limit to guarantee progress.

* With no eligible Early-only work and space left at the base limit,
  allow up to 4096 Late rows, bounded by the available prompt token budget.
  Short finishers stay whole even if their first rows precede the Late tail.
* When an oversized prompt (`remaining >= budget` or `rows < remaining`) can
  supply page-aligned Early-only backfill to fill the budget alongside short
  finishers—and the ready batch does not already fit in a single step within the
  base Late limit—limit Late work to 1024 rows. Otherwise retain the base limit
  so concurrent prompts that fit within `max_batch_tokens` are not split into an
  extra step. The first pack follows cost grants. After tail filtering, selected
  Early members can absorb spare rows within their hard caps. If room and
  member slots remain, the built-in policy visits unselected claimants once
  in the same cost window's service order. Refills obey the remaining Late
  budget, minimum chunk, page alignment and lookahead limits. A page miss
  during final validation permits one replan excluding missing slots.
  Only the rows submitted to the engine settle request and group credit.

A single ragged step can mix arbitrary restore cursors. Absolute position
affects the estimated row cost. Skipped ready requests retain their
service claims in the [allocator](../../crates/keel-scheduling/src/allocation.rs).
The built-in allocator uses `ChunkAllocator::plan_window`. It needs no
per-member wait callback. For a custom allocator, `plan_with_allocator` validates membership and
physical limits. The caller owns its service accounting.

### Performance feedback

The worker [calibrates row cost](qos.md#prefill-placement-costs) using
successful full single-member nonfinal prompt tickets without auxiliary
operations. A serial sample runs from submission to completion. With one
ticket ahead, the sample runs from the preceding ordered step completion
to the current completion. Missing or stale predecessors and deeper
pipelines provide no sample. The router calibrates future
directives with this multiplier. Replacement resets calibration. The
measurement includes time until host completion handling.

`Replica::step_tpot_us` smooths elapsed Decode or Verify ticket time per returned
token. It measures submission through host completion handling and can include
previously queued work. It does not time a whole speculative cycle.

The node sends `Replica::generation_tpot_us` in the heartbeat's `tpot_us` field.
Each running sequence records the time between successive nonempty output
completions within its local epoch. The interval includes intervening drafts,
other batches and waits. Its token count excludes provisional drafts and output
beyond the host's generation limit. The first local output initializes the
clock, including a local Hybrid prefill sample. A remote decoder starts its
clock on the first output it generates locally.

For each sequence the host multiplies both accumulated microseconds and
accumulated tokens by 0.75 before adding the new interval and token count.
It reports the equal-weight mean of the resulting per-stream ratios. Fenced
and finished sequences drop out. A retry clears the sequence clock. A zero
report indicates no sampled running stream. The host observes completions
when it drains the engine ring. Gateway delivery timestamps measure a
separate part of the request path.

When a completed Verify or fused Decode has usable observations, the replica
forwards a `VerifyObservation` and the physical member bucket to
`BatchPolicy::on_verify_bucket`. Its default implementation calls
`on_verify_result`. The observation counts only contributing members.
The replica exposes
`Replica::max_kv_tokens`, `Replica::effective_spec_width`, and
`Replica::accept_rate_permille` for node heartbeats. Policies that do not
override `on_verify_result`, `live_spec_width`, or `live_accept_rate_permille`
keep default no-op behavior.

### Component hooks

A component must supply live, distinct, pollable descriptors. Failure to
register any of them rolls back that component's registrations, detaches
it and returns a wakeup setup error. The reactor needs a wakeup or deadline
for each asynchronous dependency. The replica unregisters descriptors
before `on_slave_reset` and registers the set returned after reattachment.
On explicit shutdown, components receive `shutdown` followed by `detach`
in reverse installation order. A failed attach must allow cleanup of
partially initialized resources.

Components implement [ReplicaComponent](../../crates/keel-engine/src/component.rs). The replica calls them in registration order. `Gate::Blocked` excludes a sequence from this round. `StepFill::Pending` holds the entire candidate batch while an asynchronous dependency resolves. Use `on_not_submitted` to unwind tentative resources and `on_submitted` to bind resources to the actual ticket. A component with private engine-side state must invalidate it on `on_slave_reset`.

`SeqFacts.epoch` distinguishes retry histories at the same cursor.
Asynchronous lookups must also match the ordered members, slots and
actual step inputs before reuse. On an idle replica, a component may
return false from `prepare_profile_change` to request another scheduling
pass. The media provider evicts reusable embeddings this way. Drive the
replica and retry `start_profile_change` after these tickets retire.
Once it returns true, poll `poll_profile_change` until completion or
failure. On a committed in-session profile change,
`on_profile_activated` receives the resident capabilities. Media providers
invalidate cached device readiness when Vision goes inactive and retain
the session buffers for the next activation.

### Auxiliary work and component ports

A component exposes control interfaces through `ReplicaComponent::ports`.
Register an interface with `ComponentPorts::provide` and access it through
`Replica::port_mut`. Each interface has one provider per replica. Node and
serving code use the interface for reservation, readiness, cancellation and
tuning. Keep concrete types in component implementations and deployment
assembly. A component name identifies diagnostics and must never select
behavior. The RGB8 input path uses `MediaPort`. Other inputs can define
their own interfaces.

The RGB8 ring can exceed 4 GiB. Each `PrefetchMedia` record has a 64-bit
offset and a 32-bit byte count. A single raster must fit that count and
its aligned range must fit the ring. Reservation rejects oversized rasters
before taking ownership. A ring size that cannot be mapped fails at binding.

Use `required_features` and `required_schemas` to check the selected engine.
Use `advertise` to publish the intersection of operational component support
and negotiated capabilities. Publish a capacity only when the provider can
enforce its units. The host captures launch defaults from each new input
provider and reapplies live settings. A carried target is bounded by the
replacement provider's maximum batch size.

During `step_ops`, inspect `OpCx::seqs` and request the ready counts with
`token_demand` only when auxiliary work is waiting. Pass `AuxDemand` to
`BatchPolicy::select_round` using consistent cost and budget units. The
component owns starvation bounds and tentative reservations. Append to
the operation list and return `OpSchedule::Inline` for shared work.
For a dedicated ticket wait until the incoming list is empty, append
operations and return `OpSchedule::Dedicated`. Other producers must defer
their own operations. The session wire contract determines whether that
ticket can complete independently. Prefetch and eviction operations
require a dedicated auxiliary ticket. Mixing them with a text step is
rejected before submission. Keep slot work ordered.

Reject an invalid individual input with `OpCx::reject` and reserve a
component error for failures that invalidate the replica. For a failed
ticket, use `CompletionHost::fail_active` before releasing the component's
ticket records. The supplied predicate selects dependent requests while
the replica owns fencing and retirement.

Independent slot releases and boundary saves can proceed on an operations-only ticket
while a text component waits. The component receives an empty member list for this ticket.
This lets other requests return the capacity that the waiting component may need.

## Prefix restoration

The local cache reports a failed load if a lease loses its native record or
a required ticket. Releasing a lease drops all remaining ticket references.
A missing reference reports `CacheError::Broken` after cleanup. An unfinished
transfer keeps its physical fence until the completion arrives.

The matched prefix length and the execution cursor answer different questions. The match protects existing pages from writes. The cursor determines which tokens the engine must process to restore its private state and sample the next token.

For fixed pages, `SlotOp::SetPageTable.access` applies to the whole range.
Map the protected prefix with `READ_ONLY` and the private tail and growth
grants with `READ_WRITE`. A physical page may have multiple readers or one
writer. When a second lease borrows pages sealed by a live producer,
the ordered batch first remaps the producer's shared range read-only.
An unpublished batch leaves this permission change pending. A borrower
waits while its writer is frozen. Releases for handoff and replay precede
new mappings even if the same batch reuses a different slot.

The planner computes the replay cursor from the registered requirements. A Restore operation establishes sampler state, required snapshots and the pending input. Each member carries the immutable extent separately. See [prefix caching](../concepts/prefix-caching.md) for the aligned replay example.

## Sealing and handoff

For a [byte-backed workspace](../architecture/kv-cache.md#storage-and-restore-contracts),
the replica validates write receipts against the submitting slot, operation
or logical page, and capacity before publishing any of the batch. Both
local and distributed execution use the same planner for page loads,
request snapshots, and handoff copies. A required checkpoint component
cannot be replaced with a missing state. A missing first sample fails the
sequence before handoff. For a partial prompt the final push requires
one matching source and reserved destination at the prompt tail index
for each page kind. A writable variable-size tail with zero committed
bytes transfers its entire reservation between equal-capacity spans.
A page-aligned prompt sends no tail.

### Live request cuts

For a managed tensor-parallel cut, the source and destination must negotiate
exact resume with matching model identity, replay requirements, and complete
rank layouts. The node transports the mapped EveryPage ranges across all
ranks. The engine checkpoint carries the private state at the same logical
position. Handoff output uses fresh destination slots. Boundary references
from the source do not become destination cache hits. A prefix replay policy
does not rewind an imported slot.
For prompt cuts using a replay adapter, the `std.prompt_replay` component
retains the validated original restore plan. This keeps the adapter’s
per-group anchors stable across chunks. Physical loading is complete at
import, so the target never reissues the plan’s original copy operations.

A freshly admitted prompt or handoff can freeze before its first compute
step. The owner publishes the initial acquisition, maps and restore through
the step journal and waits for their receipts. A pending output retry must
settle before migration. KV extent publication and slot mutations use the
same control lane. A held sequence suspends growth retry timers until thaw.

A freezing source waits for any submitted draft to retire. If the proposal
still needs a Verify, the step scheduler admits just that paired Verify at
the original width and closes the chain. Its accepted tokens, scores and
mask preparation settle before the cut. A terminal Verify completes the
request through normal output handling.

Before target import, activation or abort, poll `Replica::poll_cut_window`
on the owner loop. A pending window pauses new step and auxiliary submissions
while completions, cancellations, output deadlines and progress checks continue.
A ready result applies to the current turn only. Requests sharing an outstanding
window cannot extend its 250 ms deadline. Cancel the window when abandoning
the operation. Normal scheduling resumes automatically on expiry.
If all available slots have outstanding releases, a busy import requests
a release batch even when no other step can carry those operations. The
slot stays unavailable to imports until its release receipt arrives.

A constrained cut waits for its outstanding mask preparation to finish.
An engine cancellation of a live mask fails that request. A locally
cancelled ticket retires without modifying the cursor of a new attempt.
The first manifest component, `std.constraint_cursor` version 1, binds the
scheduler to the engine's restored matcher. Its single byte stores host
cursor selection in bit 0 and self-loop eligibility in bit 1. Only values
0, 1 and 3 are valid. The inactive destination bypasses normal asynchronous
compilation. The original prompt digest covers token IDs and the ordered
media spans and digests. Unconsumed image rows require
[embedding restoration](../concepts/multimodal-processing.md).
The destination cannot sample until the checkpoint and output ownership
are accepted and the slot is activated.

## Supervised recovery and role-switch restarts

Each managed pool belongs to its activating engine session, fabric,
layout registry and cache directory. `CacheControl::workspace_owner` must
return a stable `Arc<()>` shared only by wrappers of the same directory.
Opening or replacing a replica validates these identities. A pending
extent change prevents handing off the workspace. Fabric-wide unconfirmed
DMA or lost layout access blocks activation and reopening even when the
individual KV allocations are healthy.

Install rank packings on the `Layouts` passed to `KvPoolSpec::select_plan`
and `SessionDriver::spawn_selected` before selection. A direct GPU plan
must support each rank's required handles, including host-backed packings.
Reattachment checks the replacement inventory against retained bindings.
The pool adopts the new session identity after successful reattachment.

Automatic crash recovery restarts the exact last supervised command and requires
the last successfully activated plan before reattaching Master-owned KV regions
via `PreparePurpose::Reattach`. It compares the resulting `Capabilities` with
the last successful session before publishing the replacement. Explicit role-switch restarts (`Replica::restart_with_plan`
with a [`RoleRestartPlan`](../../crates/keel-engine/src/replica/recovery.rs)) replace the
slave process, `BatchPolicy` and the complete set of role-scoped components
while preserving the Master-owned KV workspace (`preserve_kv_v1`).
Set `RoleRestartPlan.profiles` to the target template's `ProfileSettings`
for symmetric roles, or `None` for an ordinary template. Automatic
recovery retains the configured limits and restores the assigned role.
Local admission, imports and sideband submissions remain fenced while
activation is pending.
Declare a stable scope through `role_binding`. Session-scoped components
survive the switch. A role binding reports its owned buffer IDs, allocates
target buffers in `RoleBinding::prepare` and reuses those mappings in
`attach`. The replica checks ownership and stages target allocations before
detaching the live process. It retains unrelated buffers even when two
components use the same buffer purpose.
Role-switch compatibility (`compatible_for_role_switch`) requires strict invariance of
`protocol_version`, `model_id`, `cache_compat`, `page_tokens`, `vocab_size`, `kv_kinds`,
and handoff tag while allowing execution capabilities (`max_seqs`, `max_batch_tokens`,
`max_queue_depth`, `modes`, `buckets`, `features`, and schedule extensions) to change.
The retained bindings also require the same full model identity, cache specification,
backing and movement plan. Components can supply `plan_check` to validate
the replacement plan on the worker before binding. A model adapter can check
that its input task schema matches for initial launch and restart. The
replica reopens its layouts only after all component checks and attachments
succeed.
A failed installation fences the new process, discards role resources and
leaves the workspace quarantined.

The replica queues completed whole pages in depth order. A page that requires a boundary snapshot waits for its `Save` completion. A later page cannot pass an earlier pending seal. For a separate decode target, prefill also saves request state at the handoff position and supplies the first sampled token. The destination restores the predecessor history and loads the required tail and state slots before continuing.

Initial page grants and growth are bounded by the ceiling of the
negotiated context length divided by the page size. This includes
optional Decode headroom and speculative verification. The replica
checks every kind in a growth reply before staging any mapping.
Prefill-only growth ends at the final prompt page. A host cursor waiting for
its mask defers growth. An isolated plain Decode needs one row. A host
that can join a peer Draft reserves the full verification width.

When growth stalls, local cache users can release a lower-priority sequence for replay. For externally managed sequences, the replica cannot unilaterally recycle a router lease. Under sustained exhaustion with no pending growth reply, it can fail a starved sequence and report the failure to its owner.

An external Prefill has its own deadline after at least two confirmed
denials of required pages. The default is 60 seconds from readiness or
the last committed advance. `Replica::set_prefill_grow_timeout` changes
that interval and zero restores the default. A grant or committed advance
clears the denial count. Transport failures and spare-only requests affect
retry timing without supplying evidence of exhaustion. The watchdog waits
for outstanding growth, compute and transfer fences and reports
`engine.prefill_grow_starved` before draining the failed request.
The separate deadlock breaker can act sooner when no step can run.
A delayed poll can withdraw a locally queued Decode growth retry for the
selected victim. A growth request already dispatched to its owner blocks
victim selection until its reply arrives.

Growth retries wake the event loop after an exponential delay of 10 to 160 ms. After
exhaustion, a blocked sequence requests just the missing pages. Only a sequence with its
own repeated exhaustion is eligible for failure. A pending constraint mask
can unblock a peer and defers victim selection. Local admission caps spare decode pages
at workspace capacity and rejects prompts that cannot fit. A local sequence whose required
table would exceed the entire workspace fails after outstanding work drains.

Engram staging buffers remain local to the original replica. The host can
recompute rows from the prompt and retained tokens after a move. A submitted
step must retire before its cut, and a pending host lookup retains its
staging slot until the matching receipt. The model checkpoint carries the
device lookback at the consumed cursor.

## Output validation and retry

[Output feedback](../../crates/keel-engine/src/replica/validation.rs) can accept a finish, stop at a shorter boundary, fail the request, or request a retry. Only the next epoch can reopen generation. An invalid boundary fails with `output_retry_boundary`. Fencing stops new work and prevents late completions from publishing more tokens.

An in-place retry waits for outstanding steps, pending seals, and load dependencies. It keeps the lease, derives a new sampling seed, and clears provisional drafts and pending verification. If `k` output tokens survive, the next write position is `P + k - 1` for `k > 0`. The last retained token is the next decode input. For `k = 0`, replay the final prompt token. If the final full prompt page may already be shared, replay that page into private storage instead.

Externally managed sequences can retry in place. A local sequence with replay history or an active preemption goes through the queue. `retry_stats()` counts accepted retries and discarded generation tokens. Draft candidates have no published output to discard.

## Failure and replacement

The default progress deadlines are 120 seconds for prefill and mixed steps, 30 seconds for decode and speculative steps, and 60 seconds for auxiliary work. A supervised replica first cancels an expired [constraint compilation](../protocols/engine-extensions.md#asynchronous-constraints) and allows one auxiliary interval for retirement. Other expired tickets and missing cancellation receipts trigger [engine recovery within a node](../architecture/fault-tolerance.md#engine-recovery-within-a-node).

For a supervised engine, every process with access to shared mappings must stay in the coordinator's process group. `RestartMode::FenceOnly` allows retirement without reusing mappings. `Negotiated` enables reuse when the backend declares preservation of node-owned mappings. `Reattach` opts in unconditionally and requires a backend known to preserve KV. A serving launcher chooses `Negotiated` for real execution with CUDA graphs and `Reattach` otherwise.

A draining restart lets the coordinator reap its workers. For a failed
engine, the supervisor sends SIGKILL to its private process group while
the coordinator PID is still reserved. After reaping the leader it only
checks group existence, since a numeric group ID can be reused. It allows
up to 30 seconds for group exit. Unconfirmed exit prevents reattachment.
`replica.lost` records the cause in both its `error` and `reason` fields;
`replica.quarantined` records it in `reason`. A non-retryable opening rejection emits
`engine.replacement_rejected` with the attempt, code and a separate
`error` field for the engine detail. The `engine.stalled` event reports the
task, ticket and elapsed time in microseconds. Independent auxiliary
tickets have individual deadlines. Only completion of the
ordered head advances the ordered progress clock. A later reply cannot
hide a stalled head.

Disconnect diagnostics use `waitid(WNOWAIT)` so the supervisor can still
address its private group after observing a coordinator exit. Supervised
startup failures and client disposal also fence that group before reaping
the coordinator. An unsupervised child has no private-group contract.
The recovery thread can interrupt control waits using
`keel_engine_protocol::client::with_startup_cancel`. Cancellation aborts
the pending negotiation and the scope restores normal deadlines on exit.
An interrupted wait cannot establish that an in-flight mutation succeeded.

Both administrative hot recovery and automatic recovery request
cancellation of pending loads. Stopping the dedicated recovery worker
interrupts control waits during startup and preparation of a replacement.
The [recovery worker](../../crates/keel-engine/src/replica/recovery.rs) confirms that the previous process group has exited and waits for the reactor to drain transfers. Before sharing live regions, it checks device identity, layout, limits, features, and boot metadata. Discovery can report less free memory because the node already holds the original allocation. This difference alone does not invalidate the existing geometry. After preparation, the worker checks buckets, captures, and workspace reports, and confirms that the required auxiliary buffers and engine are healthy.
`Replica::replace` rejects replacement while active sequences, engine
tickets or physical transfers still refer to the old workspace.

Retaining sealed KV pages does not retain an engine's private sequence state. Eligible local requests can replay their history. The node and router handle the disposition of externally owned requests.
