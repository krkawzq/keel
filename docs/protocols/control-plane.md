# Cluster control protocol

Keel uses typed Link methods, messages, and streams for cluster coordination. A method has one reply. A
message is a notification or command. A stream starts with a typed head and carries ordered items. The
[router wire definitions](../../crates/keel-router/src/wire.rs) specify names, types, and versions.
Each Keel Link interface has one current version and payload layout.
Build the router and nodes from matching sources. Except for the router's
`router.node_heartbeat` version 1 compatibility decoder, there is no protocol
downgrade or alternate decoder for earlier layouts.

The control protocol carries placement decisions, page locations, and completion reports. Cache copies
use the transport fabric. Each replica has a separate local [engine IPC connection](engine-ipc.md).

## Elastic request checkpoints

Both endpoints must advertise `keel.node.elastic_move.v2` for
`router.elastic.command` and `router.elastic.receipt` version 2. This
includes single-rank moves. Use matching router and node builds. During
a staged update, update the router before enrolling v2 nodes. Keep old
nodes out of checkpoint exchanges until their registration advertises
support. Engine exact-resume capability remains a separate requirement.

An import grant supplies fresh destination page tables, boundary slots
and private slots. Each direct source view identifies a kind and rank,
its transport descriptor, a list of part geometries and the ordered slot
indices. All ranks of a kind describe the same logical page sequence.
The receiver requires exactly one compatible view per participating rank
when the cut has pages. In parked mode the host range starts with the
encoded payload and continues with the same page streams in ascending
kind and rank order. The logical page count includes a partial tail and
any longer protected prefix.

The [checkpoint payload](../../crates/keel-router/src/wire/elastic.rs)
travels in memory through Fabric. It includes media spans and digests,
the engine state and the output checkpoint. Opaque fields use MessagePack
binary values. Non-engine metadata is limited to 40 MiB independently of
the engine state limit. The full payload and any staged pages must fit
the granted reservation.

## Execution groups

Each assigned replica carries the same complete execution group on every
participant, plus the local member index. Only the coordinator registers that
replica. Peers in a batch agree on model and replica settings. Stale members
cannot join a prepared group. The [lifecycle](../architecture/node-management.md#distributed-execution-groups)
covers readiness gates, quiescence and coordinated retirement.
A waiting node can receive its assignment after another node joins.
During local and distributed replica startup the node watches the current router session,
matching stop and fence commands, and local termination. These interrupt
blocking engine control waits, including parallel spawn and bind workers. The launcher must bound its own non-IPC work.
Repeated build failures use interruptible backoff before rejoining.

Connector transfers count on both sides until the source acknowledges
Release or Abort. The destination request and permit stay live until both
stream retirement and write-grant release are confirmed. A released
producer can leave independently.

## Identifiers

| Identifier | Scope and purpose |
| --- | --- |
| `NodeId`, `IncarnationId` | Identify the registered node and distinguish successive sessions of a managed node. |
| Assignment generation | Identifies the workload that the node agent should run. |
| Replica ID and role generation | Identify a worker and the role under which it can accept commands. |
| `trace_id` | Gateway-generated 128-bit HTTP exchange ID propagated on preparation, preprocessed jobs and Vision commands. Zero denotes an uncorrelated library call. See [telemetry forwarding](telemetry.md). |
| `ReqId` | Identifies one logical job across queueing, retry, and handoff. |
| `LeaseId` | Identifies a cache allocation for an execution attempt. A handoff can have two live leases. |
| `TicketId` | Correlates completion with a specific cache operation. Engine step tickets belong to a different protocol. |

## Control sessions

Each remote node owns a control endpoint in a specific [Link session](../components/link.md).
A process can host several endpoints. A delayed `PeerEvent::Down` retires only the
registrations of its own session. The router checks the source recorded at receipt
before accepting queued calls and notifications. A retired executor on a surviving
connection can only settle outstanding load and migration tickets that it owns.
Those receipts cannot publish data.

A managed `NODE_HELLO` and the corresponding `REGISTER_NODE` originate from
the advertised control endpoint. A repeated hello for the same incarnation on that
session returns the existing ID and any starting assignment. An identical retry of
a live workload registration returns the allocated mappings. Changing the payload
requires a new assignment. A replacement connection performs a new handshake.

When Link runs out of space, the router retains the original destination session
and workload generation. Before sending again, it checks the owning attempt,
replicas and transfer regions. Undelivered commands roll back their reservations.
See [session ownership](../../crates/keel-router/src/router/session.rs)
and the [outbox](../../crates/keel-router/src/router/outbox.rs).

### Planned switch between masters

The [worker handoff messages](../../crates/keel-router/src/wire/handoff.rs)
use the registered control endpoint and normal Link priority in each
direction. The host authenticates the [transfer](master-migration.md),
keeps Link progressing independently of the router owner, and controls
admission, the final state image and the durable decision.

1. A exports a `WorkerManifest` covering every live remote node, including
   standby agents. B checks the transfer, then polls only the passive
   handshake. Each `Prepare` directs a worker to a distinct Link process.
   B matches `BIND` to the process name and incarnation, endpoint, node,
   workload generation and transfer key before returning `BOUND`. Only
   then can A accept `Prepared`. A gateway local to A retains its process
   and endpoint on B's remote session. Passive B rejects gateway claims.
2. After gating ingress and settling changes to membership, A stops
   dispatch, sends `Seal` and consumes reports through every `Sealed`
   marker. A worker with pending control replies or unsent reports keeps
   serving the original lane and defers the marker until a repeated
   `Seal` finds it settled. The first valid seal holds new lease growth,
   frontier reservation and reattachment calls so they cannot starve
   this barrier. Deferred growth resumes immediately after sending
   `Resumed` or `CaughtUp`, ahead of subsequent reports. A retries after
   2 ms and doubles the interval
   up to 50 ms within the same barrier deadline. An invalid binding or unavailable workload still
   fails the attempt. The markers delimit the accepted command and report prefixes
   of these exact Link sessions. Losing a session invalidates the proof.
   The effects image carries unsent commands in lane order, including
   blocked deliveries and actions produced by the last reports. Settle
   address-only shutdown and fence actions before transfer. A stale
   destination or generation blocks export.
3. Before commitment B verifies the passive sessions, merges their address
   map with the surviving gateways and rebinds the imported registrations.
   A durable abort makes A send `Abort` to every worker that might hold a
   preparation. `migration_abort_slice` preserves the exact outstanding set
   and all received `Resumed` receipts between calls. A lost original
   registration goes through ordinary session retirement, including KV
   withdrawal and request recovery. A full send queue or slow live worker
   must still acknowledge rollback. Wait for all surviving lanes before
   reopening A. Repeated aborts share one pending resume marker per
   attempt under send pressure. An abort for an older attempt cannot
   enqueue a marker inside a newer handoff.
4. After irrevocable release A sends `Activate` and waits for `Active`
   without processing ordinary router work or retiring disconnected
   registrations. B requires `Active` and then `CaughtUp` from each
   bound session. B applies the intervening retained reports before
   enabling dispatch. The host drives activation and replay in slices of
   up to 250 ms, preserving received markers and the original sessions
   between slices. Pin the original gateway replay set on the first slice,
   even if a disconnect removes a binding later. A late receipt does not
   destroy the prepared state.
   Broken bindings fail closed. An elapsed deadline cannot reverse the grant.

The [router API](../../crates/keel-router/src/router/migrate_peers.rs)
requires a remote worker control session. An embedded node must be
drained and detached before the transfer. Retired workers with unresolved
I/O holds prevent the switch. Ordinary unplanned disconnects retain the
session loss behavior described above.

## Joining and changing roles

See [node management](../architecture/node-management.md) for lifecycle and controller semantics.

1. A managed agent calls `NODE_HELLO` with its identity and inventory. The router can supply an
   assignment immediately or send `ASSIGN_NODE_SPEC` later.
   Once workload construction, `NodeMaster` initialization, pool attachments,
   and member liveness checks succeed and the TCP fabric is ready, the agent
   sends `FABRIC_LISTENING` with its node ID, incarnation and assignment
   generation right before `REGISTER_NODE`. The router accepts one hint per
   starting generation from the owning session and forwards the advertised
   socket address to active replica nodes in `PRECONNECT_FABRIC`, stamped with
   each recipient's workload identity. Each recipient deduplicates active hints
   by socket address and runs up to 64 independent background dials. The
   [transport handshake](../components/transport.md) gets a two-second
   timeout. Native attachment can take longer. The node warns on overflow
   or worker startup failure. Dropped or failed hints
   leave the ordinary lazy connection path available. Registration and region
   validation still determine readiness.
2. The node calls `REGISTER_NODE` with its actual replicas, region exports, and optional preprocessing
   capacity. It applies the returned IDs, mappings, and optional prefill assembly settings before
   serving work.
3. `NODE_HEARTBEAT` reports health and load for one assignment generation. A stale or unknown incarnation can receive `FENCE_NODE`
   and must relinquish its obsolete assignment. A replica reporting both
   `healthy=false` and `draining=true` closes placement while it settles local
   I/O. The router retains outstanding leases. The node must fence the old
   execution and outstanding local transfers before reporting a definitive
   failure without `draining`, invalidating its regions, or requesting reattachment.
   This includes host checkpoint reads and inactive import writes submitted
   directly to the transport. The node must consume their completions and
   check for lost access even after cancellation.
   Workers with local subscriptions send a separate best-effort
   `NODE_HOOK_REPORT` at most once per second from the control endpoint.
   The receiver verifies the live session, address, node, incarnation and
   generation. Each report contains at most 32 bounded summaries. Reports
   affect [monitoring](../reference/hooks.md#delivery-and-monitoring) only.
4. `SET_NODE_DRAIN` changes admission state at an increasing revision.
   `PREPARE_STOP` and `STOP_READY` bind local quiescence to a specific
   operation ID and scope. The node preserves its workload until told to stop.
5. `STOP_WORKLOAD` and `WORKLOAD_STOPPED` refer to the same assignment generation.
   A stop reason of `node shutdown` or `node shutdown after drain timeout`
   signals exit intent to local handlers. The explicit shutdown message
   still controls agent exit. The latter reason and `drain timeout` identify
   a forced drain. After a stop timeout, the original session can still report local teardown
   and [settle individual transfers](../architecture/fault-tolerance.md#tracking-physical-retirement).
   `SHUTDOWN_NODE` asks the matching agent to exit. The agent can initiate shutdown
   with `DRAIN_REQUEST`, including its remaining local timeout in milliseconds.
   See [local maintenance](../components/node.md#managed-sessions-and-maintenance).

Managed replicas with a fixed-size image embedding row can advertise
`capabilities.extensions.vision_cache_tokens` as the unsigned number of
rows that fit in the replica's embedding cache. The node derives it from
the installed media component on registration and reattachment. A missing
value leaves byte enforcement to the node. Zero means no new rows fit.
See [Vision admission](../components/qos.md#vision-admission).

The node builds `HardwareInventory` from common resources and an ordered
`extensions` map of UTF-8 string keys and values. A deployment can publish
selected attributes through `Profile::describe`. Use keys scoped to the
deployment, such as `example.socket`. The router stores the map for the
assigner without interpreting the values. Keep credentials and other private
node settings local. The map is always encoded, including when empty, because
Postcard reads the following preprocessing capability by position.

The node accepts commands from its configured router endpoint. A prefill producer may also
deliver `HANDOFF_COMMIT` directly. Within a managed session, assignments advance monotonically.
During startup the agent watches the same session, including for preprocessing-only
assignments. A newer generation for the same node and incarnation cancels
the build. The agent retires the old resources and acknowledges the stopped
generation before starting the replacement. Cancellation does not count as a build failure.
An active workload accepts a stop only for its own generation. Standby remembers retired
generations so a duplicate assignment cannot restart them. A matching `WORKLOAD_STOPPED`
after a failed build returns a starting node to standby.

The router checks the incarnation and generation before registering a managed workload.
If the assignment has stopped or been superseded, it rejects registration with
`OBSOLETE_ASSIGNMENT` (`App(2)`). The agent releases that workload and keeps its control
endpoint available for the next assignment in the same session.

For `REPLICA_REATTACHED`, the router accepts an equal-epoch retry only
when the original request and its installed workspace still match. A hot
reattach must preserve the region set and slot capacities. The router
checks a cold replacement's declared layout and exports before retiring
any remaining regions of the previous workspace.

A standalone node re-registering away from its launch placement sends
`keel.registration_home.v1` in its managed capability extensions. The
value contains the launch `role` and nullable `tier`. The router consumes
this registration-only field before validating and publishing the engine
inventory. The current role, tier and physical slot counts remain the
admission authority. The launch placement seeds the new return ledger.
New registrations get fresh IDs and clocks. Router-local overrides such
as adoption do not persist across master replacement. Managed assignments
reject this standalone field.

For a replica role change the router checks the expected generation, node health, drain
state, and pending vision work. Decode and hybrid require a nonempty tier. Prefill takes none.
An in-place role change (`restart: false`) also requires the current engine to support the
target role or advertise a negotiated P/D profile envelope. An engine restart (`restart: true`) requires `supervised_restart_v1`, resolves
any target-role template (`extra_config_json`, carrying serialized `AssignedReplicaExtra`) via
`NodeAssigner::role_extra_config`, and defers target-role capability validation until the
restarted engine completes `PreparePurpose::Reattach`.

The router marks the role pending. For in-place Prefill ↔ Decode changes
it starts [active evacuation](../design/elastic-prefill-decode.md#deferred-evacuation),
including recall of early bindings and reassignment of replayable queued
vision preparations to compatible producers. A restart or role change requires release of
all workspace owners, including retiring allocations and queued handoffs,
before sending `SET_REPLICA_ROLE`. Owners without a safe move retain their leases.
For same-engine `Decode -> Decode` tier switches (`restart: false` with current and target role both
`Decode`), the router issues `SET_REPLICA_ROLE` immediately and the node applies the new
`role_generation` and serving `tier` in place without draining or interrupting active Decode
sequences; in-flight sequences from the previous tier continue to completion under their originating
tier's accounting while still counting toward the replica's total active sequences for admission.
The router retries `SET_REPLICA_ROLE` (including optional `extra_config_json`) after 250 ms while
awaiting acknowledgment. On a restarting transition, the node rebuilds the target role's slave launch config, batch policy,
and the [role-scoped components](../components/engine.md#supervised-recovery-and-role-switch-restarts) while preserving the Master-owned KV workspace, then replies
with `REPLICA_ROLE_APPLIED` carrying the restarted replica's updated `capabilities` and
`receipt`. The router verifies the issued command identity, node incarnation, target-role mode
support, and strict KV storage / cache-domain invariance (`protocol_version`, `model_id`,
`cache_compat`, `page_tokens`, `vocab_size`, `kv_kinds`, and `handoff` tag) before atomically
publishing the new role and refreshed capabilities. Restart acknowledgments need
both metadata fields and must agree with the registered identity, target execution
role, limits and cache geometry.

A negotiated hot Prefill ↔ Decode change uses
[`std.profile_activation`](../../crates/keel-engine-protocol/ELASTIC.md).
The node permits one in-flight activation per replica. Each request uses
one nonblocking control write. A short or failed write fences the session.
The node polls replies while servicing other replicas. Only a confirmed `Unapplied`
failure permits a single immediate retry on the same session. A second
rejection quarantines the replica and reports the failure through health.
The old role stays published
and pending until a valid ACK. An ambiguous mutation or invalid engine
reply quarantines the replica. A replacement session must confirm its
assigned profile before reattachment. An in-flight activation can finish
during node drain. The drain still prevents new admission.

For [elastic KV](../design/elastic-prefill-decode.md#elastic-kv-storage),
registration and cold recovery retain total `slots_per_kind` and report
`base_slots_per_kind` and `active_slots_per_kind`. The role command carries
`kv_extent_action` with `Shrink { base_slots, mapping_gen }` or
`Expand { total_slots, mapping_gen }`. A shrink ACK carries base counts
and fresh `updated_region_exports`. A Decode activation ACK can carry
base counts and empty exports. The router keeps the base descriptors,
reserves the target mapping generation and opens Decode admission. A
subsequent shrink must use a higher generation even if expansion is pending.
When a shrink cancels preparation, the node rechecks the saved command
against the session, replica epoch, generation and drain barriers as soon
as the worker completes cleanup. Drain and disconnect discard the command.
The router retains its normal retry timer for lost messages.
Background reclaim reading a segmented tail uses the node RPC timeout.
On expiry the node cancels the transfer and waits for completion under
the existing KV cancellation fence. A late success reports failed reclaim.
Timeout alone cannot free the physical source.

The node sends `router.kv_extent_expanded` (v1) on the ordered control
queue after mapping. It carries `node_id`, `incarnation`, `replica_id`,
`replica_epoch`, `role_generation`, `mapping_gen`, `active_slots_per_kind`
and `updated_region_exports`. Only the current owner of a healthy, active
Decode replica with that reservation can complete it. A pending role
change, drain or stale epoch closes this path. The router checks every
kind and rank before replacing any exports. A mapping change also refreshes
unsent copies in the router and Link outbox, including base reads whose
descriptors were omitted because the peer knew an earlier generation.
The router clears peer knowledge,
includes the drained tail once and refreshes free slots and scheduling
limits. A complete full-capacity role ACK can also publish this state.
Repeated role ACKs cannot revert a completed expansion.

When an accepted heartbeat reports more active slots than the published
page budget for a pending expansion, the router sends a best-effort
`node.kv_extent_query` (v1). The query carries the same six identity and
generation fields as the expansion receipt. The current owner replies on
the ordered control queue only if the matching mapping is already complete.
The query never starts an allocation. A heartbeat alone cannot open slots.
Subsequent heartbeats retry missed queries or receipts while the reservation
remains valid. Disabling periodic heartbeats also disables periodic repair.

A Decode tier change retains the mapping reservation under the acknowledged
role generation. A hot reattach preserves the workspace and retargets the
reservation to the confirmed epoch. Segmented inventories require explicit
active counts for all kinds. A hot reattach cannot change the base or
report fewer slots than the published quota. A base-only report requires
every segmented tail to be closed and fully drained. Closing allocation
reduces the quota while leases, copies and retired readers may still
address those slots. A physical tail ahead of
publication still needs its expansion receipt. Repair waits for the Online heartbeat.
A cold rebuild discards the reservation and installs the replacement inventory.
Upgrade the router before enabling two-phase nodes. The engine RPCs are unchanged.

The command carries no reply metadata. A successful profile ACK carries
both resident `capabilities` and a projected `Registration` in `receipt`.
The router checks the immutable envelope, execution role, modes, captured
shapes, row and member limits, Vision readiness and KV invariants.
For fixed profiles the envelope includes `prefill` and `decode` pairs
in rows and members order, and `require_decode_graph`. The node restricts
captures to shapes attested by every rank during Prepare. The router
updates the fleet receipt, tier index and scheduling view in one turn.
A malformed profile ACK leaves admission fenced. Same-role tier changes
and legacy hot changes omit both fields. The node
retains the last acknowledgment for exact retries, including the restart flag and
serialized template, until the next role change or registration.
Administrative acceptance alone does not
publish the role. See the [transition code](../../crates/keel-router/src/router/roles.rs).

## Prefill progress

Each managed replica in a node heartbeat carries a monotonically increasing
`progress_sequence` and a `prefill_progress` array. Each producer reports
its lease, remaining prompt rows, the submitted subset still in flight and
a loading flag. A ready producer also sends `service_age` with its
`started` flag and the current service wait in milliseconds. The node
includes split and hybrid producers. Only an online,
healthy report for the current node, assignment and replica epoch can advance
the sequence. Reattachment resets the watermark. A newer sample may increase
remaining rows when an optional restore falls back to an earlier cursor.

The router owns the set of leases. Admission creates a reservation immediately.
A sample updates matching reservations only. Omitted leases keep their last
estimate. Completion of prompt computation, cancellation and retirement remove
work independently of the lifetime of the physical pages. The worker's
aggregate `queued_tokens` remains a diagnostic counter.

`NODE_HELLO` uses version 1, the registration handshake (`router.register_node`)
uses version 2, and `RUN_PREFILL` uses version 1. `NODE_HEARTBEAT` uses
version 2. Upgrade routers first. They also accept `router.node_heartbeat`
version 1 (`HeartbeatV1`) and populate the absent `PreprocessLoadReport.pressure`
field with `PreprocessPressure::default()`. Link uses positional postcard
encoding, so install matching router and node builds when method versions change.
Each `ReplicaLoadReport` reports the replica's ordered generation head
age in microseconds via `sched.decode_head_elapsed_us` so a router can
price delayed work before the next token appears, along with
`#[serde(default)]` `max_kv_tokens`, `effective_spec_width`, and
`accept_rate_permille` fields for
[Decode context-regime isolation and K/acceptance-calibrated capacity](../components/qos.md#decode-placement-costs).
Each heartbeat includes [step timing and pressure](../reference/metrics.md#cluster-activity)
and cumulative per-tier `submitted_ns` alongside the row counters.
The directive carries a local share, row-cost curve, calibration multiplier,
launch allowance, optional member limits and handoff lead. Registration
supplies the worker's [cost policy](../reference/configuration.md#prefill-cost-policy)
and `prefill_share_barrier` flag.
`node.update_replica_sched_params` uses version 2 and carries optional
`prefill_assembly` and `prefill_share_barrier` updates. Install matching
master and node builds. Engine IPC and tensor layouts are unchanged.

## Online tuning

The admin gateway and router use version 1 of `router.admin.replica_resource`
and version 2 of `router.admin.cluster_status` for placement controls and the resource
snapshot (including `qos.prefill_share_barrier`). Use matching builds for these Link calls. The node role command
and acknowledgment remain at version 1.

The [summary query](../reference/admin-api.md) uses
`router.admin.cluster_summary` version 2 between the admin listener and
the router. Both replies expose [elastic loan state](../reference/admin-api.md#fleet-inventory),
`policy.prefill_share_barrier`, and per-pool [eviction counters](../reference/metrics.md#physical-pools-cache_pools).
The summary shares the cluster status request type. Its reply wraps the
status and fleet inventory together. The router skips cloning engine
registrations and reads frontier free counts from the pool free lists.
Both the writable and the read-only listener support this GET request.

The [managed runtime interface](../operations/runtime-configuration.md)
uses process-local requests to the router owner. The router publishes
[TUNE_NODE and TUNING_ACK](../../crates/keel-router/src/runtime_tuning.rs)
as version 2 and version 1 Link messages respectively. Each update carries a complete node override,
optional prefill assembly settings, optional `prefill_share_barrier` state, and optional model-owned preprocessing bytes.
The latter are JSON encoded by the custom launcher. Install matching
worker and master binaries before using these controls.

A target stamp combines the master revision, node ID, process incarnation,
assignment generation and the first registered replica ID. The node checks
its router endpoint and registration before acting. It rejects incompatible
settings, remembers the latest outcome and answers duplicate deliveries
without reapplying them. The router checks both the sender and stamp.
Every 500 ms it retries the latest revision for registrations without an
acknowledgment. A new registration receives the latest settings. A negative
acknowledgment requires a corrected revision. No engine IPC record changes
are involved.

## Gateway ownership

The serving gateway calls `CLAIM_GATEWAY` before allocating registered request IDs. The
[issuer](../../crates/keel-router/src/router/gateways.rs) binds the block to the source endpoint,
session, and gateway instance. Simultaneous gateways need distinct IDs. A live conflict returns
`gateway_in_use`.

| Bits | Meaning |
| --- | --- |
| 63–48 | Gateway ID |
| 47 | Registration flag |
| 46–24 | Encoded block generation |
| 23–0 | Sequence within the block |

A renewal includes the previous block. Retrying the same renewal returns the issued block. A disconnect
retires the session's blocks and initiates cancellation of its jobs. The router does not reuse an
issued generation during its lifetime. The allocation state is in memory, so callers cannot assume
persistent uniqueness across router restarts. Low-level callers using unregistered IDs must ensure
uniqueness themselves.

`CLUSTER_INFO` lets the gateway discover usable routes. `LOCATE_PREPROCESS`
carries the tier and returns a worker address. The preprocessing heartbeat
reports sorted [admission headroom](../components/gateway.md#tier-admission)
by tier, with the empty name covering unlisted tiers. An empty list means
the worker has no extra tier budgets.
The gateway forwards `CLUSTER_INFO.key_hints` to the preprocessing worker.
Its `physical` field identifies the physical key namespace. The `usage`
field carries opaque model-owned bytes for optional reporting keys.
`BillingIdentity` distinguishes explicit IDs, body digests and malformed
values from absent IDs and stays outside scheduling metadata.
The worker may supply `usage_seed`, `usage_keys` and `shared_page_keys`.
The original tenant survives preprocessing. Before queueing the router
corrects stale physical keys according to its own namespace. Accounting
keys and identities are consumed on first admission before replica dispatch.

For binary Link messages, each job token array is a length-delimited
byte string. Each group of at most 128 tokens starts with a width byte
from 1 to 4 and carries that many little-endian bytes per ID. Only the
last group can be short. Job page keys, optional usage keys and output
continuation keys are byte strings of little-endian 128-bit words.
Human-readable serialization keeps arrays. See [field codecs](../../crates/keel-router/src/packed.rs).
Use matched builds of all peers and preprocessing workers.

The gateway submits a completed job with `SUBMIT_JOB` and checks the reply's `accepted` field. For
registered IDs, submission must come from the owning session and name its own endpoint for responses.
`CANCEL_JOB` also requires the owner. The gateway sends it on the
same normal-priority FIFO as `SUBMIT_JOB`. A full send queue arms Link
capacity notification. The mux retains up to 65,536 pending cancellations per router
and discards stale retries when the session changes. Delivery beyond this
bound is best effort. The router cancels the session's requests on disconnect.

The router coalesces queued retries for drain barriers, workload stops,
writer grants and move activation or abort. Each operation keeps its FIFO
position through backpressure. Delivery or invalidation releases the retry
key. A new generation can queue independently.

## Execution messages

| Exchange | Contract |
| --- | --- |
| `PREPARE_VISION` → `VISION_RESULT` | Both v2 records start with a router-issued 64-bit attempt number. The node echoes it for every success and error, including cache hits and delayed replies. The router checks the reporting node, request, replica and current attempt. A new attempt invalidates earlier queued commands and replies even on the same replica. Deploy matching router and node builds. |
| `RUN_PREFILL` | Deliver the job, lease, page tables, load dependencies, and scheduling directives to the prefill node. |
| `PREFILL_LEAD_TRIGGER` → `PREPARE_DECODE` and `BIND_DECODE_TARGET` | Report producer progress. Both commands use version 1 with `striped_kinds` as the first field. The router populates `striped_kinds` for [striped push](../architecture/kv-cache.md#striped-push) when the transfer crosses nodes, the prompt exceeds 256 pages, the decode replica is receipt-aware, and both nodes advertise `keel.node.striped_push.v1`. Unstriped commands and watermark updates use the same version 1 messages with an empty `striped_kinds`. A watermark preserves the initial grant. |
| `RELEASE_DECODE_TARGET` → `DECODE_TARGET_RELEASED` | Recall an early binding by request ID and both leases. P acknowledges only once the destination is closed to further writes and all prefix pushes have completed. Its unbound `PREFILL_DONE` provides the same proof. Router then cancels D's preparation and waits for its retirement before reuse. A missing acknowledgement cannot release a reservation. |
| `HANDOFF_COMMIT` and `PREFILL_HANDOFF_SENT` | Commit to the decoder and report the bound lease pair to the router. |
| `PREFILL_DONE` → `START_DECODE` | Queue a completed prompt for a later pull when the early path has not taken effect. |
| `HYBRID_PREFILL_DONE` | End the prefill charge on a locally continuing request. |
| `OFFLOAD_HANDOFF` → `HANDOFF_OFFLOADED` | Move handoff data to host staging under a specific ticket. |
| `KV_LOADED`, `SHARED_LOAD_DONE` | Report a load and notify dependent workers of shared ticket outcomes (`SHARED_LOAD_DONE` uses `Prio::Normal` to preserve FIFO ordering behind `RUN_PREFILL` / `PREPARE_DECODE` / `START_DECODE`). |
| `HANDOFF_STATE_LOADED` | Release the decoder's temporary handoff grants after all corresponding state loads have completed. |
| `SPAN_WRITTEN` | Commit a write against its live lease, region, descriptor, write generation and reserved address before sealing or handing off the object. |
| `CHECKPOINT_READY` | Mark a hybrid prompt snapshot eligible for publication when its source lease ends (legacy GPU checkpoint path when host frontier pools are disabled). |
| `RESERVE_FRONTIER` → `RESERVE_FRONTIER_REPLY` | Reserve an optional host Frontier Group (`HostLocal`, falling back to `HostPool` or skipping without blocking admission) and optional outbound transfer slot (`need_src_state_slot`) for prompt or terminal output capture. |
| `FRONTIER_WRITTEN` | Publish or abort a completed host Frontier Group write with receipt, epoch, slot generation, intervals, anchors, witnesses, and payload size; joined with confirmed `SEAL_RANGE` progress before becoming searchable. |
| `FRONTIER_READ_DONE` | Release the pinned host Frontier Group (and any `SealedPageClone` source pin) after replica reads fence, reporting whether the optional restore executed or fell back to `R`. |
| `GROW_LEASE`, `SEAL_RANGE` → `SEAL_PROGRESS`, `FINISH_LEASE` | Request more pages, publish bounded idempotent physical page batches (with contiguous progress acknowledgment), and report terminal execution (`physical_depth`, `confirmed_tokens`, and optional accounting `output_keys`). |
| `RECLAIM_MOVE` → `RECLAIM_DONE` | Execute a background move and report its outcome. |
| `KV_ACCESS_LOST` | The registered node reports transport quarantine with its node ID and incarnation. The router checks the control endpoint and incarnation before withdrawing the node. |
| `REPLICA_REGIONS_INVALIDATED` | A live node notifies the router to immediately evict only a single failing replica's retired GPU regions during Tier-2 cold rebuild, preserving Host KV, Host Frontier, L3 storage, and sibling replicas. |
| `REPLICA_REATTACHED` | Explicit RPC handshake after single-replica Tier-1 hot reattach or Tier-2 cold rebuild completes. Validates monotonic `replica_epoch`, registers fresh global `RegionId`s and exports on cold rebuild, resets stale accounting, and returns the region IDs to install. Only a healthy `Online` heartbeat for the committed epoch after installation restores placement and KV transfers. |
| `RECOVER_REPLICA` | Router command (triggered by `POST /admin/v1/replicas/{id}/recover`) instructing an active node to clear a replica's circuit breaker and initiate recovery (`force_cold` selects Tier-2 cold rebuild). |
| `REGION_FAILED` | Discard imports for inaccessible regions. With `retired_through` absent, drop only the listed regions. A full retirement carries the peer incarnation and assignment generation, including for followers without their own logical regions. See [workload retirement](../architecture/kv-cache.md#workload-retirement-and-remote-shards). |
| `CANCEL_ON_NODE` | Stop work, respecting outstanding transfer and execution fences. |
| `PREPARATION_CANCELLED` | The bound decoder reports `(ReqId, LeaseId)` when it discarded its preparation before starting execution. Replay after an uncertain push requires this proof. An ordinary `FINISH_LEASE` cannot authorize replay. |

`RUN_PREFILL.restore_pos` selects a verified checkpoint, with the copy
descriptions in `loads` and state destinations in `private_slots`. When host
frontier retention is active (`REGISTER_NODE.frontier_pools`), `RUN_PREFILL`
delivers optional frontier/tail copies in `optional_frontier_loads` (tagged with
`optional_frontier_tier`) and sets `frontier_capture` on `RUN_PREFILL`,
`PREPARE_DECODE`, and `START_DECODE` so prefill and decode nodes know whether to
reserve optional host frontier captures.

`RESERVE_FRONTIER` verifies the request, lease, cache domain and sending
node. Pool registration checks the byte budget and one region per snapshot
and full-page kind. Each lease may reserve one prompt and one output
capture. The router determines the authorized tenant scope and returns it
in the grant, even when physical page keys are shared. The node uses the
granted scope for the witness chain. The request must include
`need_src_state_slot`. The grant must include `src_state_slots`, which
can be empty.

The node requests a fresh source with `need_src_state_slot` when the
decoder released the incoming handoff slot or the prompt capture can
still read its state. `FRONTIER_WRITTEN` reports completion or abort. The
router consumes one fenced receipt per reservation and checks that the
anchors belong to the producer's confirmed path at the requested cut.
On lease retirement it collects unused grants, including lost RPC replies.
A failed remote writer or reader keeps its lease behind the transport
fence until the corresponding accesses have stopped.

When a prompt capture is outstanding, the producer sends a successful
`PREFILL_DONE` or `PREFILL_HANDOFF_SENT` inside `FRONTIER_PRODUCER`
(`router.frontier_producer`, version 1, `Done` or `Sent`). The router
holds the physical source lease and its authorized request scope while
processing the normal decode transition immediately. The producer sends
`Drained` on the same ordered channel after all of its capture receipts.
Only the owning session with the matching request and lease may remove
that hold. Physical reuse requires both this acknowledgement and release
by the main P/D flow. A lost producer requires a confirmed I/O fence.
Deploy matching Node and Router binaries before enabling retention.

`FINISH_LEASE` and failed producer reports still wait for the last
reader, including on cancellation and seal timeout.
The node includes pending reservations and deferred reports in drain
readiness. After a read, `FRONTIER_READ_DONE` retires the host pin and
any sealed-page copy pins. A failed optional import or transfer falls
back to the surviving full pages. Timeout requests cancellation and waits
for physical completion before the destination can be reused.

`HANDOFF_COMMIT.span_lengths` lists valid lengths for pushed variable pages
after the decoder's existing prefix in table order, followed by the
variable handoff state lengths in kind order. The decoder verifies the
lengths against its own grants before installing them. The router derives
the same page lengths from the producer's committed descriptors when it
processes `PREFILL_HANDOFF_SENT`. The queued pull carries lengths in the
source descriptors. Slot and span data travel with the active grants.
The router checks the sending endpoint against the request and lease
before processing `FINISH_LEASE` or `HANDOFF_STATE_LOADED`. Only a live
decoder can release a handoff slot early. A duplicate load acknowledgement
cannot free state allocated for a later capture. A cancelling decoder keeps its
remaining grants until its physical fence resolves.

A node sends up to 64 pages per `SEAL_RANGE`. The reporting endpoint must
own the request and lease. The reported token extent must cover the end
of the batch. A stale or unknown owner receives a rejection at its own
endpoint. The node accepts progress only for the current request, lease
and epoch, up to the queued depth. Pending finishes keep the node awake
at the RPC deadline and prevent a successful drain until the finish has
been handed to the control queue. On rejection or timeout, the node
reports only the confirmed depth.

The router can receive a clean terminal receipt ahead of the last batch.
It returns the decoder scheduling charge immediately and allows up to 30
seconds for reordered cache reports once the handoff has settled. A
current-epoch rejection or expiry closes the lease at the contiguous
directory depth. A duplicate finish cannot extend that window. This timer
never substitutes for a producer, load or execution fence. Cancellation
during an early push keeps the target allocated until the producer also
stops writing, even when the decoder has already finished.

A failed span commit or page seal stops further publication from that
lease. Otherwise the next page key could attach to the rejected page's
position. Execution and transfer fences still govern physical release.
When a producer loses a first-writer conflict, the decoder pulls the
unpublished full pages directly from that producer alongside its partial
tail and state. These private pages are protected inputs and cannot extend
the canonical chain. Tail-only staging cannot carry this suffix, so the
producer retains its workspace until the pull completes or is cancelled.

`CANCEL_ON_NODE` and `REGION_FAILED` use the same normal-priority Link queue as admission,
binding and transfer commands. This keeps invalidation and cancellation behind earlier
commands on the same connection, including during socket backpressure. A failed router
relay of `HANDOFF_COMMIT` cancels the decoder and retains its lease until the decoder
acknowledges cancellation or the node is fenced.

Prefill queue time runs through acceptance of `RUN_PREFILL` by Link, or
through `take_actions` for an embedded router. A full link keeps the original
deadline armed even though the request has left the queue and reserved
its KV lease. The wait gauges include this interval, while the queue size
excludes admitted jobs. Expiry returns `prefill_queue_timeout`. Expiry and cancellation
before acceptance release the reservation locally, drop the stale command
and publish no prompt history. Once accepted, the worker must acknowledge
cancellation before the router can release any in-use slots. A retry or
a queued handoff carries forward all earlier waiting time, including
backpressure, and excludes actual prefill execution.

Use matching router and node binaries. The router supplies authoritative
`PromptUsage` at local admission, early decode preparation or queued
handoff. It records `physical_hit_pages`, `best_candidate_tokens`,
`history_tokens` and `cached_tokens`. A missing history observation differs
from a known zero. The prefill producer only reports a physical match.
When the model supplies a `UsageContinuation`, the decoder uses its chain
seed or last key and logical block size to extend the accounting prefix. On
success it returns those accounting keys in `FINISH_LEASE.output_keys`. If
that list exceeds the Link frame limit, the node sends the finish
acknowledgment without `output_keys` while preserving `physical_depth` and
`confirmed_tokens` so the router can settle physical publication and release
the lease. Only `SEAL_RANGE` (acknowledged by `SEAL_PROGRESS`) publishes
physical slots, independently of billing or `output_keys`. `SEAL_RANGE`
batches are bounded (up to `MAX_SEAL_RANGE_PAGES`), idempotent on duplicate
replay, carry lease epoch and predecessor identity, and enforce first-writer
canonical incarnation on concurrent writers; early decode `SEAL_RANGE` and
`FINISH_LEASE` messages arriving before `PREFILL_HANDOFF_SENT` are buffered
under the binding until prefill handoff settles.

A successful remote producer includes the same `HANDOFF_COMMIT` in
`PREFILL_HANDOFF_SENT.relay_commit` even if Link accepted the direct send.
A missing or blocked direct route also uses the relay. Local delivery
requires no redundant relay when enqueue succeeds. The decoder matches
request, replica and decode lease before activation. A cancelled or
activated preparation fences duplicates through its decode lease. A
newer attempt for the same request may receive a direct commit before
its preparation arrives. A late `GROW_LEASE` reply applies only to the
request, replica and lease that issued the call.

`router.grow_lease` v1 addresses a logical page range. The replica sends
the next unacknowledged lease index in `first_page` and a positive
`additional_pages` count. The cursor includes cached pages. If output replay
detaches the final shared prompt page from the engine table, that page still
occupies one lease entry. Further retries reuse the private replacement.
The router rejects gaps and returns
the requested slice of each EveryPage table, allocating only the missing
suffix. Retries can change the count after a lost reply. The replica allows
one outstanding call per lease and advances its cursor only on a grant.
Nodes emit `node.grow_lease_rpc_failed` for send or reply failures.
Router and node must use the same method version.

When the producer cannot import the destination regions it reports a failed
`PREFILL_HANDOFF_SENT` with the `import decode target regions failed: ` prefix
and leaves cancellation to the router. A negative direct commit would race
the decoder's `PREPARATION_CANCELLED` response. The router can queue a
replacement prefill only for an unactivated receipt-aware binding. The
original decoder must confirm cancellation of that exact lease before dispatch.
A terminal decoder report supersedes the queued retry.

After receiving a valid commit and finishing prefix copies, a decoder may
also report `PREPARATION_CANCELLED` if the runtime declines admission as
busy or draining and the response stream has never opened. The router
joins this receipt with the successful producer report for the exact
binding, in either order. It holds the destination until the producer
write fence settles. Only receipt-aware bindings with no activation,
terminal output, seals or frontier writes qualify for a bounded prefill
retry. Upgrade the router before nodes that can send this unsolicited
receipt. An older router only handles it during cancellation.

`TRIM_SALT` delegates to the installed usage policy. A policy may apply the
requested limits separately in each billing domain and sum the removals.
With no policy the returned counts are zero.

Before a response stream opens, the router can report failure to the gateway via `JOB_FAILED`. The
generating node opens `RESPONSE_STREAM` with a `ResponseHead` and sends `EncodedChunk` items directly
to the gateway.

The [chunk directory protocol](../../crates/keel-router/src/chunk_wire.rs) separately covers worker
registration, inventory snapshots, synchronization, and spill. Its availability affects tokenization
cache reuse independently of KV leases.

See [disaggregated serving](../architecture/disaggregated-serving.md) for message ordering and
[fault tolerance](../architecture/fault-tolerance.md) for release conditions.

## Request endpoints and transfer receipts

`REGISTER_NODE` carries typed, tagged registrations. Private and Leased endpoints contribute local routes to cluster discovery, with no workspace allocation. `START_REQUEST` carries a reserved permit, prepared inputs and an optional leased transfer. `REPLICA_REPORT` carries pressure, cache observations, cuts, transfer results, activation, rejection, terminal outcome and retirement. A router validates the sender against the registration.

For managed push the exclusive decode lease identifies a transfer. The producer sends its manifest digest after all writes complete. The destination checks its load dependencies, stream and span bounds before reporting activation. The router joins both proofs before publishing dependent seals or consuming a buffered finish. A leased connector uses `TRANSFER` with separately ticketed ReserveRead, ReserveWrite, Execute, Import, Activate, Release and Abort. A lost activation response cannot authorize another decoder.
