# Node

A node process can host several inference replicas.
[`NodeMaster`](../../crates/keel-node/src/master.rs) drives their local Rust wrappers and communicates
with the cluster router. Each wrapper has a separate engine connection. A node can also contribute
preprocessing capacity and host or file-backed cache storage. The
[execution model](../architecture/execution-model.md#event-loops-and-cpu-work)
describes parallel managed polls and the per-round stream delivery limits.

## Registration

In managed mode the [node agent](../../crates/keel-node/src/agent.rs) announces its inventory with
`NODE_HELLO`. It can wait in standby or receive an assignment. A `WorkloadFactory` turns the assignment
into local resources. The agent keeps its control endpoint across workload changes and reports the
stopped assignment generation when a workload ends.

`NodeMaster` registers actual resources with `REGISTER_NODE`. Standalone nodes can register directly.
The registration tags each endpoint as Private, Leased or Managed. Only Managed receives workspace pool and region IDs. Native generation uses a request permit. A Leased transfer additionally requires a live grant. The reply maps local resources to cluster identifiers. The node applies
registration-time scheduling parameters before making replicas available.
[Reply validation](../../crates/keel-node/src/master/registration.rs) checks the requested
node, endpoint count, resource types, workspace widths, ordered pool kinds and unique
replica and region IDs before replacing mappings. A malformed reply fences the node.

For managed workloads see [assignment generations](../protocols/control-plane.md#joining-and-changing-roles).
Standalone `NodeMaster::reregister()` cancels work from the old registration and returns
`Ok(None)` while local execution or KV transfers still use the workspace. Keep driving the
node during this interval. It submits the RPC automatically once the workspace is idle.
`Ok(Some(call_id))` identifies an outstanding RPC. Use `is_registered()` for readiness
because the old node ID remains available during recovery. A drain also waits for the
replicas to finish releasing slots and for the mover to complete its transfers.

A standalone node that submitted a registration with RDMA KV exports
refuses to publish that workspace again, even if the registration reply was
lost. Router disconnect fences the workload. Retire the old workload and
its transport before starting a new session. A locally idle mover cannot
prove that a peer has stopped using a previously exported key.

Standalone re-registration includes native request drivers alongside managed
drivers. The node cancels active requests and waits for retirement, then sends
all drivers in stable order. New replica IDs start fresh permit sequences.
A driver with outstanding connector grants cannot rebind. An explicit request to
re-register returns an error while those grants are held. Losing the router
before retirement fences the affected workload. Managed agents rebuild the
assignment on a new session.

### Planned controller handoff

Managed agents can keep one assignment, its region catalog, fabric and
response streams through a [master migration](../protocols/master-migration.md).
The [handoff handler](../../crates/keel-node/src/handoff.rs) follows the
control endpoint between standby and active workloads. Standalone nodes and
local controller endpoints do not participate.

1. The current remote controller sends `Prepare` over its registered
   session. The node checks the workload identity and connects to the
   successor at a distinct Link name. A matching `BOUND` on that exact
   session confirms preparation. The current controller still owns dispatch.
   The first attempt binds the cluster, epoch and term supplied by the
   current controller. The host authenticates both controllers and owns
   the durable decision.
2. The source stops dispatch and sends `Seal` on the normal FIFO. The
   worker rejects unsafe cuts, including outstanding router RPCs,
   backpressured reports, recovery, drain barriers and busy native or
   elastic drivers. Retry an aborted attempt with a fresh ID. During a
   successful seal, engines and transfers continue. The node queues new
   reports in its control FIFO (65,536 entries), defers lease growth and
   reattachment, and skips optional output frontier grants. Queue overflow
   follows the ordinary control-failure path. A workload with chunk reporting
   must provide `WorkloadOptions::chunk_migration` to pause the reporter and
   resume it on the chosen controller.
3. Before commitment, `Abort` restores reporting to the source. After
   durable release, `Activate` advances the term once, switches the
   registration probe and fences the previous controller. The successor
   receives `Active`, retained control reports in order, then `CaughtUp`
   on the same session. A duplicate activation only repeats the
   acknowledgment. Late commands and disconnects on the previous control
   session cannot retire the new one.

An unexpected loss of the current control session still invokes the
ordinary failure policy. A passive connection alone never grants authority.

### Native request retirement

A native dispatch keeps all 64 permit bits. The high word selects the
native role generation and the low word selects the dispatch within it.
The replica incarnation and output epoch remain independent. Compare the
complete attempt identity before accepting a delayed result.

Cancellation stops publication immediately. A published request must
still produce its terminal receipt within the engine control timeout.
This interval includes command backpressure. A repeated cancellation or
a validation retry cannot extend the deadline. Expiry marks the session
lost. A failed private driver with no sideband work retires its requests
and reaps its child off the serving loop. A failed leased driver or lost
access to shared buffers requires a physical fence.

The node checks `ReplicaRuntime::is_quiescent` in addition to its live
request count. An outstanding auxiliary read, unconfirmed transfer or
quarantined grant blocks a successful drain even after logical accounting
has settled. Custom leased drivers must attest physical quiescence.
The response stream has its own lifetime. Failure to open or deliver a
response retires its parser and pending setup even if the engine
already released its permit.

Keep the Link address and transport peer address distinct. Link delivers commands and responses. The
transport fabric moves cache data. A node resolves remote region descriptions on demand through its
`RegionCatalog`.

### Remote region imports

The [node import queue](../../crates/keel-node/src/master/imports.rs) keeps socket
setup, descriptor resolution and RDMA key imports off both the node loop and
the Link driver. In-process loopback descriptors can resolve inline. A worker
calls [`RegionCatalog::prepare_import_until`](../../crates/keel-engine/src/catalog.rs)
outside the catalog ownership lock. The node loop runs the returned commit,
which checks retirements for the exact pending regions and workload versions,
then compares the expected rank mappings before publication. An unrelated
owner leaving the cluster cannot invalidate this batch. Losing the session
discards outstanding commits. Queued commands also retain their local
replica epochs and role generations. A recovery invalidates old grants even
when the replacement serves the same role. Removing a peer preserves any local mapping
that has since taken the same region ID.

If the fabric disconnects while Link stays online, a repeated announcement
with the same version and identical descriptor can redial and resolve the
registration on the import worker. Publication replaces the stale mapping
atomically. An old handle stays invalid, and late commits cannot overwrite
a newer mapping. See [router recovery](router.md) for reannouncement.

The router can omit descriptors after their first announcement. Commands
that use those regions wait for publication, including writes to a decode
target. The node preserves order for each request on a replica and lets
independent peers progress while waiting. During an engine KV extent
mutation, new prefill, preparation and decode grants for that replica wait
in the bounded import queue even if their descriptors are cached. This
keeps fresh prefix DMA out of the publication boundary. Cancelling a queued decode preparation
acknowledges the unused lease immediately and retains its region announcements
for later grants. Once local DMA starts, cancellation waits for completion.
An elastic checkpoint import also resolves its descriptors on a
worker and rechecks the session, destination grant and deadline before
submitting DMA. Disconnect discards unresolved checkpoints. Submitted
transfers retain their completion fences.

For an [elastic request checkpoint](../protocols/control-plane.md#elastic-request-checkpoints)
the source verifies the output budget before sealing the writer. The node
uses its managed worker pool to encode the confirmed output suffix, hash
and verify checkpoint data, and rebuild the destination output parser.
The worker releases the destination staging region after decoding the
payload, before preparing the parser. Only the owner loop can publish the resulting
receipt or install the verified state. A cancelled job cannot publish a
late result. Direct and parked copies cover every declared rank of each
fixed `EveryPage` kind, including replicated layouts. Distinct virtual
page groups with different rank sets require a separate mapping and are
ineligible for this layout. The destination checks the active mapping,
rank inventory, geometry and slot bounds before submission. It installs
the engine state only after the complete transfer ticket succeeds.

A destination polls for a short [engine control window](engine.md)
immediately before installing, activating or aborting an inactive slot.
It issues at most one such mutation per replica per turn. Aborts and
committed activations precede new imports. A duplicate import can replay a
ready receipt only after the first report and before cancellation. The
Gateway acknowledgment reserves a physical stream for the destination.
The parser joins the stream table only after the engine activates the
slot, so output feedback always has a live recipient. A rejected channel
can retry after a short delay. Losing an acknowledged channel before
activation aborts the inactive import. Attachment and activation share
one absolute `rpc_timeout` deadline. Normal work runs between windows.
An abandoned window is cancelled. After activation, a closed channel
cancels the decode even while the first frame is buffered. An engine
failure uses the restored encoder to preserve the HTTP or SSE error.

Retiring or cancelling a CPU staging or verification task waits for the
owner to discard its result before returning its credit. On disconnect
the node can defer local re-registration while it drains unpublished
CPU-only work. Published network KV and unconfirmed remote readers retain
their independent isolation requirements.

A node queues up to 1,024 commands and allows up to 64 concurrent import
workers, including checkpoint resolution. Queue or worker exhaustion fails
the affected command through its normal failure receipt. The node applies
one absolute `rpc_timeout` deadline across dependencies, dialing and every
rank resolution, including checkpoint imports. Expiry stops new I/O.
An optional frontier lookup uses the remaining budget after required
mappings are ready. A timeout in that phase permits the required transaction
to commit and the request to continue without the snapshot. An in-progress
native call can still run to completion. Graceful teardown joins workers
before releasing the fabric.

Reclamation involving a remote mapping uses `rpc_timeout` even without a
replica owner. Expiry requests cancellation. Lease retirement still requires
a completion or a fence. Local background reclamation has no network deadline.
Speculative [preconnects](../protocols/control-plane.md) have a separate limit.

## Managed sessions and maintenance

The [session loop](../../crates/keel-node/src/agent/session.rs) binds each
accepted hello to a Link session and a fresh incarnation. A terminal
admission rejection ends the daemon with an error. A busy router can
be retried. A managed workload accepts lifecycle commands only from
the bound router endpoint and session. Drain, stop and shutdown
commands must also match the current workload generation.

A cordon closes compute and preprocessing admission. The worker rejects
a delayed preprocessing RPC so the gateway can locate another worker.
Accepted jobs can finish decoding stashed media. The router issues
`PREPARE_STOP` after clearing the request and cache dependencies of
the operation. The [local barrier](../../crates/keel-node/src/master/lifecycle.rs)
then closes media admission and waits for the worker, replicas, active
requests, output streams and control queues to become idle. A compute
pause allows independent cache moves. A full pause or shutdown also
blocks new moves and waits for the local mover. Remote access and
outstanding transfer leases remain the router's responsibility.

`STOP_READY` echoes the operation and workload identity on the normal
control FIFO. It leaves the workload and its registrations intact.
A newer admission revision resumes a paused workload. The node ignores
stale revisions. On `STOP_WORKLOAD` the agent tears down the assignment,
drops the worker guard and sends `WORKLOAD_STOPPED`. The standby agent
can acknowledge a retry for a stopped generation and receive either a
new assignment or `SHUTDOWN_NODE`.

The managed launcher owns a [transport fabric](transport.md) and layout
registry per assignment. Pausing retains both. Stopping drops the worker
guard, disconnects transport peers and releases the assignment's transport
before reporting `WORKLOAD_STOPPED`. A new assignment reopens the original
advertised address and reinstalls model transfer planners. A failed reopen
fails that assignment. The Link control endpoint stays bound in standby.
The stop receipt records local teardown. Remote DMA obligations remain
subject to the [router's retirement fences](../architecture/fault-tolerance.md#tracking-physical-retirement).

The `workload.torn_down` event measures replica and worker teardown in
`duration_us`. On `workload.stopped`, `duration_us` covers the assignment's
entire lifetime and `transport_retire_us` measures fabric retirement.
After a replica replacement the event loop installs new readiness watches
even if the OS reused a descriptor number. A `node.replica_watch_failed`
event signals a failed registration. The loop retries without treating
the replacement's descriptor set as fully registered.

The managed launcher maps SIGINT and SIGTERM to the agent's local
shutdown request. With the default `graceful_shutdown` mode the agent
sends `DRAIN_REQUEST` with its remaining time, keeps polling the workload
and waits for the master to finish the shutdown protocol. One monotonic
deadline covers the active and standby loops. If the deadline expires,
the agent exits locally. A disconnect or local timeout cannot establish
a successful evacuation. A synchronous workload build checks for local
termination when the factory returns.

After ordinary connection loss or a fence, `rejoin` discards the old
workload and requests a fresh assignment. `await_controller` requests
standby in the new hello and `exit` terminates the daemon. An agent with
quarantined KV backing stays isolated until explicit shutdown. See the
[configuration reference](../reference/configuration.md) for node settings.

## Shared and private resources

| Scope | Resources |
| --- | --- |
| Node | Control endpoint, fabric, layouts, region catalog, background KV mover, stream table, and response queues. |
| Replica | Local slot and page tables, engine connection, batch policy, component state, outstanding engine tickets, and recovery status. |
| Request | Input references, placement and lease identifiers, transfer dependencies, output state, and cancellation state. |

### Local cache partitions

[CachePartitions](../../crates/keel-node/src/group.rs) groups local engine
sessions using their negotiated state contracts. Every pair sharing a
directory must support prefix transfer in both directions. One-way routes
and unrelated domains can coexist in separate directories. Parallel launch
partitions the negotiated sessions in assignment order before any workspace
bind. A node with multiple cache domains defers page-key derivation until
the router chooses a domain.

Managed launch can overlap preprocessing with engine startup. The worker
source stays inactive until its final domain and admission settings are
installed. An adapter implementing `Deployment::launch_group_with_partitions`
can notify the host after negotiation. The parallel group launcher waits
for each binder to signal workspace materialization before starting tiers.
`SessionDriver::notify_before_prepare` supplies this signal after binding
validation. This lets engines open the required GPU contexts before host
pinning and overlap Prepare with tier allocation. A binder that drops its
sender skips the early notification. The returned group must retain the
same directory owners
and member contracts. Other adapters finish launching before tier allocation.
All tasks finish before publication. A failure cancels sibling IPC waits
and stops allocation at tier boundaries. In-progress kernel calls can still
delay teardown.

Each directory has its own logical region numbers. The node assigns unique
transport IDs in its shared layout registry for workspaces, staging, frontier
and storage. `KvPool::layout_regions()` gives the pre-registration workspace
IDs used by `NodeMaster::local_to_global_region`. Keep those IDs for later
lookups, including after re-registration. Rollback retires the directory
entries and transport mappings in their respective namespaces.

[Node tier construction](../../crates/keel-serving/src/serving/tiers.rs)
divides each configured node budget equally across distinct cache domains.
Remainders go to the earliest domains in assignment order. Each enabled share
must accommodate at least one slot or complete frontier group. A domain
gets one persistent hierarchy using its first member's layout. Reachability
is checked separately for each source and destination. Shared staging and
frontier arenas require uniform geometry within the domain. With multiple
domains, file-backed tiers place each domain in its own `domain-{index}`
subdirectory, numbered from zero in assignment order.

Managed hosts can attach an [AgentObserver](../../crates/keel-node/src/agent.rs).
Startup rejection uses the normal build failure path. Reactor notifications
must return promptly. The serving adapter exposes these transitions through
[local hooks](../reference/hooks.md). A workload stop follows transport
retirement and precedes the stop acknowledgement to the router.

### Memory and storage

For anonymous local storage see [file lifetime](../reference/configuration.md#storage-file-lifetime).
The following file naming rules apply to persistent volumes.

A [host pool attachment](../../crates/keel-node/src/config.rs) can supply independent handoff staging
slots. File-backed storage opens one file per kind and materialized rank for `EveryPage` and `Boundary`
data (`1` canonical rank for `replicated: true` kinds, giving `TP×` Host and L3 slot capacity for the
same byte budget, and all ranks for sharded or rank-specific kinds such as `Handoff` state).
When upgrading an existing local TP>1 storage directory to `replicated: true`, pre-existing
`storage_p*_k*_r{1..N-1}.kv` files are no longer opened and should be removed manually to reclaim
disk space (the node does not auto-delete unreferenced rank files so shared filesystem directories remain
safe). Direct I/O requires aligned parts, including offsets retained by slot-major
layouts. The node sizes each kind with the same packing alignment it uses to open
the files, including rank-group rounding. An unsupported direct open falls back to
buffered I/O while retaining the planned geometry.
Private handoff state follows the [handoff path](../architecture/disaggregated-serving.md).

A fixed `EveryPage` kind can partition its ranks into `G` ordered groups.
The directory and page tables use logical slots. Slot `i` selects group
`i % G` and row `floor(i / G)` on that group's ranks. Each rank allocates
`ceil(slots / G)` physical rows in workspace, persistent storage and staging.
The engine receives this physical count during attachment. For a byte budget,
the node accounts for rounding separately for each kind, including replicated
kinds with one group.

A span arena has one physical backing per rank. The workspace descriptor count
bounds the number of live objects. By default each descriptor reserves enough
space for `max_object_bytes` rounded up to the kind's `align`. A workspace may
set a smaller `arena_bytes` limit, aligned and large enough for at least one
maximum-sized object. Persistent tiers and staging reserve the full worst-case
capacity independently of that limit. The node exports the kind's sharding
description with each rank so the receiver can select a transfer planner.
Register every named planner on the node before allocating the workspace or
storage tier. A missing planner prevents the node from publishing that route.

File regions require offsets and lengths aligned to the file's configured alignment.
For a span kind, set `aligned_payload` only when every reported payload length is a
multiple of the kind's alignment; storage registration requires this guarantee and an
alignment divisible by the file's direct-I/O alignment. Fixed `EveryPage` and `Boundary`
kinds with sub-4 KiB part lengths (such as small fixed-part kinds) automatically
use buffered storage with 64-byte packing. A state-only replica can use handoff
staging without provisioning persistent page storage.

Workload build failures emit the full error text in both `workload.build_failed` structured
events and stderr, and managed nodes emit per-phase startup timings (`workload.build_phases`:
replicas, host pools, frontier pools, storage pools and preprocessing).
`total_us` measures wall time from planning through local assembly after
model loading. The phase times can overlap. `pools_total_us` is the sum
of the three tier times. `workload.built` includes loading and startup hooks.
`kv.workspace_bound` separates materialization (including device allocation
and registration) from engine activation (including Prepare). If a later tier or
preprocessing fails during construction, the builder releases unpublished
layouts and invalidates the associated cache regions before retrying.

## Handoff transfer deadlines

A finished Prefill step does not imply that the last page has reached Decode.
The node arms the owning replica's load deadline when it submits a pre-transfer,
final delta or prepared decode prefix copy. A zero load timeout disables this
deadline. An offload from a replica uses its load timeout. An offload
without a replica uses the node RPC timeout.

Client cancellation requests cancellation of matching mandatory copies immediately.
At the transfer deadline the node cancels the outstanding ticket and reports the
owning replica as draining. It keeps polling and retains the source and destination
leases until the transport confirms completion. Even a late success after the
deadline fails the handoff. If cancellation still lacks a terminal result within the cancellation fence
window — `3 * rpc_timeout` (default 90 s) for transfers that write local KV,
and `6 * rpc_timeout` (default 180 s) for outbound-only transfers — the node
[fences the workload](../architecture/fault-tolerance.md#tracking-physical-retirement)
and withholds ordinary completion reports. Outstanding engine-owned copies
cancelled on load timeout or replica loss, as well as cancelled background
reclaim and frontier capture (which have no request deadline), follow the
same two-tier physical grace period. The mover records each
ticket's first cancellation, including region invalidation and cold rebuild.
Reregistration cancels outstanding moves and discards old logical replies.
Repeated attempts cannot reset the physical deadline. A timeout never authorizes
buffer reuse.

## Driving a workload

[`NodeMasterSource`](../../crates/keel-node/src/runtime.rs) registers the Link endpoint, the mover, and
replica wait descriptors. It installs a waker for work produced by other threads and schedules the next
deadline. The chunk and stream-build queues retain shared waker references.
They release their locks before invoking a waker or dropping the previous
registration so a callback can safely reenter the queue. Detaching the
source removes the waker and descriptor registrations.

Call `NodeControl::drain_and_wait` from outside a runtime loop to wait synchronously.
Inside a loop callback it requests drain and returns immediately. Dropping the controller
on a loop delegates shutdown to a worker so the loop can detach the source. An external
owner still waits for shutdown. Keep the controller alive until a required graceful drain
has completed.

During a turn the node advances several independent queues.

1. Flush pending control messages, receive commands, and handle registration progress.
2. Retry media RPCs, collect prepared decode work, and process completed transfers.
3. Drive output streams and pending chunks. Poll each replica within the work budget.
4. Translate replica notices into cluster events, report prefill progress, and update health after recovery.

The [control queue](../../crates/keel-node/src/master/control.rs) preserves the order of
reports to the router. A heartbeat triggered by a state change, including the first
Online report after reattachment, retains its position and snapshot under backpressure.
This applies even with periodic heartbeats disabled. A periodic sample can skip a turn
while a heartbeat is already queued. When Link is full, the node waits for `SendReady`.
It retries the head report at the RPC timeout if necessary. A persistent stall,
a terminal send error or a backlog exceeding 65,536 reports invalidates the registration.
Standalone nodes register again. Managed agents apply their disconnect policy. The agent also retries
a blocked `WORKLOAD_STOPPED` up to the RPC timeout. Link admission provides no remote
processing acknowledgment.

A replica can pause for missing pages, vision dependencies, or an engine completion while the node
continues polling other replicas. The [serving thread pool](../../crates/keel-node/src/execution.rs)
runs tasks on the `preprocess`, `media`, and `stream` lanes. The stream lane has weight 4 and reserves
one worker when decode runs with at least two workers. Media concurrency is capped at half the workers,
rounded down with a minimum of one.

## Output and flow control

The generating node constructs a response stream addressed to the original gateway. Its shared stream
table maintains separate parser and feedback state for each request. Encoded frames travel directly to
the gateway, so an output token does not require a round trip through the router.

[`NodeMasterConfig::new`](../../crates/keel-node/src/config.rs) sets per-request pending limits of 256
frames and 16 MiB. A slow stream can be aborted when it exceeds a limit. These buffers are separate
from the HTTP connection's write budget. The same constructor sets a one-second heartbeat interval and
a 30-second control RPC timeout.

The node checks retry timers only for streams with pending frames. Opening a response
stream has a five-second budget for a full queue or a pending peer connection. Once open,
the node retains the front frame and its byte charge across temporary
[Link backpressure](link.md#ordering-and-backpressure). Closing the receiver cancels
generation even if the sender is waiting for credit.

For lifecycle examples, see the [agent tests](../../crates/keel-node/tests/agent_lifecycle.rs) and
[node integration tests](../../crates/keel-node/tests/node_e2e.rs).

## Following physical execution

Use the gateway's request identifier to find the trace on the master. Match
`node.received` against the router's dispatch by replica, role generation and
lease or permit. The node binds the trace when it receives the job, including
when it prepares Vision input ahead of prefill. A request can have a producer
and a consumer on the same node. Their grants and terminal events are separate.

| Record | Interpretation |
| --- | --- |
| `node.vision_result` | The node reports a failed Vision operation or permission to proceed. With overlapping gather, Vision may still be running. |
| `engine.kv_load` | From submission of the replica's own prefix, handoff or optional frontier transfers through observation of their last completion. Includes queueing and pacing between waves. A request with no such transfers emits no sample. |
| `engine.waiting_shared` | Time waiting for prefix tickets owned by other requests. The built-in local cache and router-managed replicas track these separately from their own transfers. A custom cache can implement `CacheControl::shared_load_pending` for the same precision. |
| `engine.waiting_constraint` | Time waiting for asynchronous constraint compilation and warm replay after activation. `compile_failed` identifies a failed compilation. |
| `node.kv_move` | Time from tracking an asynchronous mover ticket to observing completion. The kind distinguishes prefix loads (`decode_prefix`), local striped push replication (`decode_fanout`), pre-transfer, final delta, offload and reclaim. |
| `node.kv_move_timeout` | A transfer exceeded its deadline. `awaiting_cancellation` distinguishes an expired cancellation grace period from the first cancel request. |
| `node.replica_transfer_unconfirmed` | An engine-owned copy remained pending through the cancellation grace period. |
| `node.decode_activated` | A prepared consumer accepted a push handoff. Preparation time can overlap producer execution and network activity. |
| `engine.first_sample` | The host accepted the first output of a managed sequence. The consumer of an imported token does not count it a second time. |
| `engine.sequence_ended` | Physical step work, peak batch membership, speculative work and output epoch. For completed Prefill tickets, `prefill_first_submit_us` measures activation to first submission, including loads. `prefill_after_step_us` covers last completion to release observation. Ticket durations may overlap. |
| `engine.request_decision`, `engine.first_delta`, `engine.request_end` | Native driver measurements from queueing each attempt, including retry. A decision can reject work before any delta. |
| `node.native_terminal`, `node.native_retired` | The output terminated and the permit retired. Transfers may delay retirement. |
| `stream.first_parse` | `parse_queue_us` covers the first token append to the slot through the first worker claim, excluding any earlier buffering during parser construction. |
| `stream.parse` | First and last worker turns. Cumulative worker time includes calls into the synchronous encoding sink. |
| `node.response_opened` | Link accepted the response stream head. Compare with `stream.published` and the gateway socket write. Surface filtering can delay the first visible output. |
| `node.response_transport` | Payload bytes and frames accepted locally by Link, queue peaks and time with pending frames between flush attempts. Check [gateway delivery](../reference/metrics.md#gateway-delivery) for client socket writes. |

The three loading intervals can overlap. Each stops independently. Compare
them with `node.kv_move` for push fanout that finished before activation.
All durations use host clocks and include completion polling latency.
A dependency with `completed=false` was still outstanding at cancellation or
load failure. The transfer timer continues until the physical reads retire.

Fine-grained records are subject to trace sampling. Progress reports are
coalesced within a sequence. Failures carry bounded categories or numerical
protocol fault codes. Use the gateway terminal record to classify HTTP
outcomes. In particular, `node.cancel_received` establishes receipt of a
cancellation, and `node.lease_finish_requested` describes a local request to
finish a lease. Neither proves that transfer fences have cleared.

The metrics below use a process-wide scope. Heartbeat samples for multiple
local nodes share the same gauges. The maximum TPOT gauge uses active
managed replicas, with zero when no sample exists.

| Metric | Measurement |
| --- | --- |
| `keel_engine_step_duration_seconds` | One observation per completed ticket, including ops-only tickets. Includes host queueing and completion handling. |
| `keel_engine_batch_members_total` | Member count of those completed tickets. Mixed members share one ticket duration. |
| `keel_engine_prefill_submitted_tokens_total` | Physical prompt rows accepted by the managed engine ring, including later aborted work. |
| `keel_engine_generated_tokens_total` | Accepted managed outputs and native deltas or produced cuts. Includes work later replayed after validation. |
| `keel_engine_spec_draft_tokens_total`, `keel_engine_spec_accepted_tokens_total` | Draft candidates returned by the engine and accepted drafts reported by Verify. |
| `keel_engine_native_duration_seconds` | Native attempts that reached a valid engine end record. |
| `keel_engine_kv_load_seconds`, `keel_node_kv_move_seconds` | Replica-owned transfers and asynchronous node moves, respectively. |
| `keel_engine_waiting_shared_seconds`, `keel_engine_waiting_constraint_seconds` | Independent wait distributions for shared prefix tickets and constraint preparation. |
| `keel_engine_depth2_reject_*_total`, `keel_engine_depth2_submitted_total` | [Dependent draft decisions](../concepts/speculative-decoding.md#queuing-draft-behind-verify) and accepted submissions. |
| `keel_engine_adaptive_vw_used` | Mean rows per successful member in the latest batch with valid ragged Verify feedback. Skipped and faulted members do not contribute. Use increments of `keel_engine_adaptive_verify_rows_total` divided by increments of `keel_engine_adaptive_verify_members_total` for a member-weighted interval mean. |
| `keel_node_active_prefills`, `keel_node_active_decodes`, `keel_node_prepared_decodes`, `keel_node_native_permits` | Last heartbeat's physical ownership counts. Hybrid requests use the active decode table through local prefill. |
| `keel_node_pending_reports`, `keel_node_pending_moves`, `keel_node_outbound_streams` | Outstanding reports, KV movements and direct output streams at heartbeat time. |
| `keel_node_managed_unhealthy_replicas`, `keel_node_max_generation_tpot_seconds` | Managed replica availability and maximum generation TPOT from available heartbeat reports. |
