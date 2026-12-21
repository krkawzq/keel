# Node management

The master runs membership, maintenance and retirement on the router loop.
An administrator, an embedded scheduler and a managed agent can each
request work. The same [operation manager](../../crates/keel-router/src/router/lifecycle/mod.rs)
serializes changes to a node. An external controller owns infrastructure
decisions such as provisioning a replacement machine.

## Identity and authority

| Scope | Identity | Lifetime |
| --- | --- | --- |
| Master | Epoch | One router process or embedded router |
| Directory entry | Node name | May be reused by a replacement |
| Instance | Node ID and incarnation | One registration, including planned session changes |
| Control route | Link endpoint and session | One connection |
| Workload | Instance and assignment generation | One installed assignment |
| Distributed execution | Master epoch, group name and group epoch | One committed member placement |
| Replica role | Replica ID and role generation | One applied role |
| Operation | Master epoch and operation ID | One management command |

A managed [hello](../../crates/keel-router/src/router/membership.rs)
passes the admission policy before the router assigns work. A standby agent
receives an assignment later. The agent registers actual capabilities and
exports. Only successful registration opens scheduling. A failed single-node
workload build leaves the agent available for another assignment. A startup deadline
also covers agents that never finish loading.

If a hello reply times out, retrying a live incarnation returns its existing ID
and any starting assignment. A retired incarnation on the same Link session
instead receives `OBSOLETE_ASSIGNMENT`. The agent applies its disconnect policy and uses a
fresh incarnation on rejoin. Repeated build failures, premature member exits
and retired hello replies share an interruptible exponential backoff up to
30 seconds.

The master exposes the connection, workload, admission, health and cache
state separately. A healthy cordoned node can finish its existing requests.
A degraded node can still have healthy replicas. Cache access summarizes
the node, while the directory decides eligibility per region. A heartbeat
updates measurements for one generation. It cannot undo an administrative
cordon. Read the [control protocol](../protocols/control-plane.md) for wire
ownership and [node guide](../components/node.md) for the agent loop.

### Planned control session transfer

During [master migration](../protocols/master-migration.md),
`RouterEndpoint::migration_participants` enumerates node and gateway
endpoints by source address, Link process name and process incarnation.
`migration_gateways` selects the gateway owners, including those local to
the source. Several endpoints can share one process. The host keeps the
target passive until it verifies the physical owners and completes the
activation barrier.

The topology image preserves registration replies, ordered execution
groups, assignment and replica generations, ID allocators, gateway block
ranges and issuer seed. Settle worker tuning before capture. Import
rebuilds execution followers and region routes, reconstructs timestamps
relative to the capture origin and clears region announcement hints.
The host must confirm fabric identities and exports before scheduling.

On the target, `migration_rebind` requires an address mapping for every
participant. It checks each endpoint ID, process name, incarnation and
live session before changing any owner. A source-local endpoint may
become remote. The source gateway retains its request blocks on that
session. A new gateway must claim a distinct gateway ID while the old
one is live. Ordinary disconnects still follow the retirement path.

## Distributed execution groups

A managed node advertises its inventory before receiving work. The
[batch planner](../../crates/keel-router/src/router/assignment.rs)
validates every participating node, incarnation, endpoint and device against
a single cluster snapshot. Each group requires one assignment for each
member of the same ordered rank placement. The router reserves the entire
batch before returning work in the arriving node's hello reply and sending
assignment commands to waiting peers. An empty plan leaves the agent
waiting. An invalid plan reserves nothing and produces a workload failure
event. The planner uses the router's eligibility predicate before matching
member slots. An automatic plan skips nodes held in standby, previously
stopped workloads, pending management operations and outstanding I/O
fences. This leaves other eligible agents available to form a full group.
An explicit start can select standby and stopped agents once I/O has drained.
The router rechecks eligibility before committing the placement.

Member zero registers the only schedulable endpoint for its group. The other
members register the same way as ordinary nodes and omit that replica from
their endpoint lists. A node can also host other groups. The router gates
managed and native admission until every required member registers and is
healthy and active. A process heartbeat cannot override a member cordon.
A cordon or pause closes all endpoints that depend on the selected member.
Other endpoints on its peers continue to serve. Wait for all member
registrations before treating a single node's active lifecycle as evidence
of group readiness. The dependencies endpoint reports the placement.
Role or tier replacement, recovery and reattachment of just one distributed
coordinator are disallowed. Install a complete group instead.

A node agent tears down its local workload and transport together. A stop,
restart or retirement therefore includes all workloads connected through
shared *agent instances*. This includes colocated replicas managed by those
agents. Separate agents sharing a physical machine remain independent.
Inspect `affected_nodes` in the drain preview. Submit a planned stop when
all members have registered and are free of conflicting operations.
The router closes admission across the set before starting evacuation,
waits for every local quiescence barrier, then requests stops. Acknowledgments
must cover every stopped workload before a restart can reserve the next
epoch. A shutdown or deregistration only removes the requested daemon.
The other agents remain stopped. Use a complete new placement after a
member leaves. Starting a stopped group without an explicit assignment
reuses its full placement when all members still match.

A lost member, startup failure, invalid registration or timeout retires
the connected workload set in one router turn and sends fences to the
surviving agents. Recovery requires fresh registrations. Losing the
coordinator or a control connection does not establish DMA quiescence.
The same [physical retirement rules](fault-tolerance.md#tracking-physical-retirement)
apply to all affected workloads.

## Operations and barriers

Resolve a name once at submission. Use the epoch, incarnation and generation
from a snapshot for conditional changes. A repeated active command returns
its operation ID. A conflicting command is rejected unless it explicitly
cancels a reversible drain or stops a starting workload. The master retains
active operations and the last 1,024 terminal records in memory. A client
request ID is scoped to that retention window.
The master accepts up to 4,096 distinct request IDs in the window.
Reusing an ID for a different command returns a conflict.

| Command | Completion condition |
| --- | --- |
| Cordon | The master excludes new compute, preprocessing and KV allocations. |
| Compute pause | Requests and local execution are idle. Independent cache reads can continue. |
| Full pause | The master also blocks KV routes, waits for physical readers and obtains a local transfer barrier. |
| Resume | The master reopens eligibility. Check replica health and the next worker report before relying on capacity. |
| Cache migration | The selected scan and its submitted copies settle. Inspect skipped, failed and blocked work. |
| Workload stop | A managed agent confirms teardown of the matching generation. The agent stays registered. |
| Restart | The same agent completes the stop, then registers a fresh assignment generation. |
| Shutdown or deregistration | The master removes membership after the workload stops and requests agent exit. Check actual process exit separately. |

A managed pause retains the workload, its registered regions and its
assignment generation. Cordon and pause suspend checkpoint access without
dropping idle checkpoints. Evacuation can discard private checkpoints in
its selected regions. A preview reports projected capacity, lost routes
and cache constraints. It makes no reservations.

A planned drain closes admission, then runs request completion and selected
[KV evacuation](kv-cache.md) concurrently. With `requests=finish`, a running
generation may still extend its own lease using free slots in a cordoned
workspace. The router checks request ownership and all component quotas
before granting pages. The exception excludes new leases, fills, failed
regions and regions explicitly selected for evacuation. If a stream may
outgrow its available workspace, close new admissions and wait for its
completion before evacuating or discarding the associated cache. A chunk worker reports a frozen
inventory and finishes transferring ownership when evacuation is requested.
Verification checks the selected source regions. A scan that found no target
may finish with live data and keep a drain blocked. The master then freezes
new KV transfers and checks outstanding directory references. The managed
agent acknowledges local quiescence before teardown. A standalone registration
has no managed process owner. Its operator is responsible for local shutdown
and confirming physical release.

The deadline policy can continue waiting, abort a reversible operation or
force a stop. An abort restores prior admission. It cannot undo published
copies or cancelled requests. Force cancels remaining jobs and keeps
unconfirmed I/O isolated. The router retries an unacknowledged stop until
the later of the remaining drain deadline and 30 seconds after the first
stop command. During construction and teardown, the agent can own the
control endpoint without producing workload heartbeats. The stop deadline
governs this phase. An actual Link disconnect still triggers retirement.
If the deadline expires, the router retires the instance with `StopTimeout`.
For shutdown or deregistration it also sends the exit command to the original
agent session. A [late stop acknowledgment](fault-tolerance.md#tracking-physical-retirement)
leaves the failed operation and retirement in place.
The [signal path](../components/node.md#managed-sessions-and-maintenance)
reserves part of the agent's remaining deadline for the final handshake.
An agent exit makes the entire group's stop irreversible. It supersedes
individual pauses and migrations. All participants honor the earliest
remaining drain budget and force a stop at expiry even when an earlier
operator request would have waited or aborted. A superseded restart reports
cancellation. Only agents that requested exit or were selected for removal
leave membership after the stop barrier. A partially prepared group that
cannot enter a coordinated stop is retired together.
Configure a deadline shorter than the surrounding process supervisor's
grace period. A last node with cache data can lack an evacuation target.

## Failure and rejoin

The custom launcher defaults to immediate retirement on a lost connection
or expired heartbeat. A configured suspicion interval applies to heartbeat
expiry. A matching heartbeat during that interval can restore service.
Confirmed retirement is permanent for that instance. The router withdraws
a failed batch before choosing retries and records outstanding I/O separately.
See [failure handling](fault-tolerance.md) for request replay limits and
transport proof requirements.

A returning agent can exit, retry with a new incarnation or request standby.
Rejoining creates a new directory entry and new allocations. Reconcile
the replacement against the latest desired state. The default router stores
membership, operations, events and maintenance intent in memory. A controller
that needs intent to survive a master restart must store it externally.

## Extension points

The router calls these policies synchronously. Keep them short and perform
network requests and other blocking work outside the owner loop.

| Extension | Decision |
| --- | --- |
| [NodeAdmissionPolicy](../../crates/keel-router/src/router/policies.rs) | Accept, keep in standby, delay or reject a managed hello |
| [NodeAssigner](../../crates/keel-router/src/policy.rs) | Return a complete batch from `plan_assignments` using the inventory and current cluster |
| [NodeLifecyclePolicy](../../crates/keel-router/src/router/policies.rs) | Choose suspicion grace, recovery intent and deadline behavior |
| [RequestRecoveryPolicy](../../crates/keel-router/src/router/failure.rs) | Accept an offered replay or fail a request |
| [CacheMigrationPolicy](../../crates/keel-router/src/migration/plan.rs) | Select a reachable pool from validated candidates |
| [ClusterSchedulingPolicy](../../crates/keel-router/src/router/policies.rs) | Submit a workload-bound proposal from a sample of cluster changes and queues |
| [TransportFenceProvider](../../crates/keel-router/src/router/io_fence.rs) | Supply independent proof for an exact retired workload |

The [service defaults](../../crates/keel-serving/src/management.rs)
install [admission and lifecycle policies](../../crates/keel-router/src/membership.rs). A deployment can customize the
router through `Deployment::management`. For instance, a controller can
request standby on launch, choose a workload, then use `submit_for` with the
observed epoch and workload identity. Use `operation` to follow completion.
Policy proposals pass the same state checks as an administrator's command.

The managed master can subscribe to events using
[cluster event hooks](../reference/hooks.md). Each subscription has a
bounded queue and a dedicated worker for external commands or Rust callbacks.

An out-of-process controller can read a cluster snapshot, follow the
[event stream](../reference/admin-api.md#watch-cluster-events) from its
cursor, and reconcile changes by submitting conditional commands. A
`CapacityRequested` event expresses a need for external provisioning.
Use a fresh snapshot after cursor expiry or an epoch change. Slow or
disconnected subscribers do not participate in request recovery.
