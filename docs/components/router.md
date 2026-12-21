# Router

The cluster master hosts a [`Router<P>`](../../crates/keel-router/src/router.rs). It owns scheduling
state and emits `RouterAction` values. Embedders can inspect these actions directly or use
`RouterEndpoint` to exchange [control messages](../protocols/control-plane.md) over Link.

## State and ownership

See [node management](../architecture/node-management.md) for lifecycle operations and policy hooks.

| Module | State |
| --- | --- |
| [Cluster](../../crates/keel-router/src/cluster.rs) | Node incarnations, lifecycle, preprocessing workers, replica roles and load, pools, and staging grants. |
| [Cache](../../crates/keel-router/src/cache.rs) | Page directories by domain, mappings to cluster IDs, leases, load tickets, and migration barriers. |
| [Queues](../../crates/keel-router/src/queue.rs) | Preprocessed jobs, per-tier handoffs, deadlines, and queue accounting. |
| [Requests](../../crates/keel-router/src/router/request.rs) | Active prefill, generation, cancellation, and retiring decoder allocations. |
| [Capacity](../../crates/keel-router/src/router/capacity.rs) | Per-replica limits, resource accounting, and per-group service history. |

A heartbeat supplies measurements such as worker usage and time per output token. Router-side
reservations bridge the gap between issuing a command and receiving fresh measurements. For instance,
early binding charges reserved sequences and KV tokens on the decoder. A queued pull charges an active sequence
and reserved KV tokens. Both become active generation charges when the handoff succeeds.

When a completed prompt supersedes a decoder preparation, the queued pull waits for
the old reservation to retire. A preparation still in the local outbox can be
cancelled locally. That cancellation schedules another placement pass even if no
more messages arrive. A delivered preparation still requires remote confirmation.

The [admission path](../../crates/keel-router/src/router/admission.rs) indexes queued work by request
ID. Enqueue sequence numbers distinguish a fresh attempt from stale FIFO entries for the same request.
A blocked candidate can yield to a shorter job while retaining its queue age.
In a managed-only fleet, after policy validation, a full request queue or a
token buffer larger than the remaining byte budget returns the corresponding
queue overload before page hashing and placement checks. These errors take
precedence over later placement errors. Fleets with native permits still
consider direct admission. The final enqueue checks all byte and tier limits.

When a base Prefill replica is temporarily serving Decode and can be
recalled, early binding requires at most one estimated step remaining and
either a readable full page or a report that the entire remaining prompt
is submitted. Completed prompts may use the usual queued handoff on any
eligible decoder. This keeps a slow prompt gather from reserving the loan
for its whole duration.

For a role change, the requested `qos.rebalance` event reports worker
`active`, router `reserved` and `early_bindings` separately. These can
overlap. On application, `drain_us` spans request to first command readiness,
`delivery_us` ends at first Link acceptance or direct action collection,
and `ack_us` covers the interval until the router accepts the receipt,
including retries. A command retry preserves the first delivery timestamp.

Group drain barriers belong to one operation cohort. A delayed cancellation
or stop receipt cannot advance a replacement cohort with the same node IDs.
A role switch preflights all segmented regions before closing any extent.
If a connector endpoint disappears before dispatch or permit transfer, the
router fails the transfer through its quarantine path.

## Scheduling queries

`RouterConfig::query_threads` defaults to inline execution for embedders.
The [serving configuration](../reference/configuration.md) selects a thread
budget for the master. A private pool starts lazily for batches of at least
four queries whose off-critical-path page work amortizes dispatch; smaller or
single-dominant batches stay inline. The router participates and joins all
active reads before using their results in queue order. Failed thread startup
falls back to inline execution.

Prefill warms at most the first 256 queue entries within the admission
budget. The policy can still inspect the whole queue. Decode reads only
the charged window. Each queue visit can reuse physical prefix counts for
the same domain instance, directory revision and ordered replica and
workspace pool pairs. Decode also checks the sealed length. A boundary
requirement needs a fresh lookup. Rebinding or leaving the queue discards
the entry. Cached counts never cross a migration.

With a Link driver attached, the outbox defers normal writes and wakes the
driver. Urgent traffic uses immediate writes. See [ordering and backpressure](link.md#ordering-and-backpressure).

## Follow a request through the router

The Gateway supplies a 128-bit trace identity in the preprocessed job. An
accepted submission binds its internal `ReqId` to this trace. A duplicate ID
rejection uses the submitting trace and leaves the live binding intact.
Vision preparation carries the same identity before a KV lease exists.
Correlate the trace with the router's master epoch, attempt and physical
lease or native permit when comparing events from several processes.

| Observation | Meaning |
| --- | --- |
| `router.rejected`, `router.admitted` | The admission result and queue depth. A native admission waits for command dispatch. |
| `router.blocked` | A new queue blocker, such as tier quota, a closed handoff window or insufficient KV space. Repeated sweeps suppress the same reason within a queue visit. For `prefill_pages`, compare `required_pages` and `available_pages` on the closest `candidate_replica`. A `prefill_page_hold` defers younger work for an [aged page request](../concepts/quality-of-service.md#control-prefill-admission). |
| `router.workspace_pressure` | Compare requested pages, free capacity, growth debt, pins and reclaim progress. Each stage, replica, pool and kind combination emits at most once per second. The limiter holds at most 4096 keys. |
| `node.grow_lease_exhausted` | The node counts every denial and reports up to 64 distinct leases per 10-second window. Check `current` before attributing a late reply to the active attempt. |
| `qos.proposal` | The first sampled proposal in a queue visit, with projected queued work, Prefill, gather and downstream times in microseconds. The candidate count covers the inspected Prefill pool. |
| `router.send_blocked`, `router.send_unblocked` | A command waited for Link capacity or an earlier send to the same target. The final event reports the elapsed interval and whether delivery succeeded. |
| `router.dispatched` | Link accepted `RUN_PREFILL`, or a direct embedder took the action. `prefill_queue_us` includes the current queue visit through acceptance. `cumulative_wait_us` also includes prior waits across retries. |
| `router.decode_prepare_dispatched`, `router.handoff_push_receipt` | An early decoder reservation was sent and the matching producer receipt was processed. Follow the two leases separately. |
| `router.decode_queued`, `router.decode_admitted`, `router.decode_dispatched`, `router.handoff_pull_receipt` | A queued pull waited for a live allocation, dispatched and received its transfer result. `decode_queue_us` ends at local admission. |
| `router.request_dispatched`, `router.connector_receipt`, `router.native_usage`, `router.permit_released` | A request runtime used a private or leased endpoint, or transferred execution through a connector. Engine-reported cache and replay counts appear only when supplied. |
| `router.retry`, `router.vision_retry` | Recovery requeued work or allowed input preparation to run again. The logical identity survives the retry. |
| `router.terminal`, `router.failure` | Logical outcome and, on failure notification, the classified error. Queue-only exits have zero physical attempts. The Gateway reports client delivery independently. |
| `router.fence_pending`, `router.fence_cleared`, `router.lease_deferred`, `router.lease_release` | Cancellation and transport fences can outlive a terminal outcome. Check the release result and the retired node's outstanding I/O. |

For a split request, the indexed summary reports the latest observed
dispatch as a pair, `decode_node` and `decode_replica`. A preparation
sets `handoff_mode` to `push` and records `prepared_decode_node` and
`prepared_decode_replica`. A queued dispatch sets it to `pull` and
updates the destination pair even if the replica changed within one node.
A pull with preparation fields means both paths were observed in that
attempt. Check the receipts for transfer success. A new Prefill attempt
clears the preceding target and handoff timings.

Detailed lease, connector and fence events follow the trace retention
policy. Queries can have gaps under overload. The dedicated management
journal remains available through the [admin API](../reference/admin-api.md).
Its structured audit events carry the master epoch, journal sequence, node
incarnation, workload generation and operation identity when available.
`router.retirement` reports a classified reason and cache and request impact.
Free-form error messages, prompts, tokens, tenant identities and cache keys
are excluded from these events.

The router samples queue and live lease, pin and ticket gauges on scheduler
turns at most once per second. The KV pool capacity and usage gauges sum
physical slots across kinds from cache maintenance snapshots. Compare them
as slot counts, since slot sizes can vary across kinds. The per-request wait
histograms cover successful Prefill dispatch and Decode queue admission.
The queue block transition counter counts changes of blocker. The existing
[planning counters](../reference/metrics.md#prefill-planning) count evaluations.

When all producers are at their sequence or admission limits, the router
keeps domain sweeps and producer demand current and skips placement. It
checks capacity again on the next turn. During continuous saturation,
each capacity scan revisits only new arrivals, newly bound entries,
released vision placements and entries still waiting on retirement. A complete
projection can restore the single-domain fast path after outliers leave.
Enqueue stamps distinguish retries from cancelled entries. Once placement resumes, the
next saturation scan starts at the queue head. QoS ends a proposal
batch as soon as its projected Prefill slots run out.

## Prefix selection

Use `ClusterCache::prefix_routes` for repeated reachability queries in one
placement round. It borrows the cluster and directory and checks global
transfer availability at most once. For named layouts or unavailable
regions the view compiles directional transfer eligibility by native region.
When all sources are reachable, the directory hit is sufficient. With
chained keys, `reachable_chain_prefix` can also use certified resident paths
and share a scan between destinations with identical source sets. Pass only
a current directory hit for that chain. Use `reachable_prefix` to check
boundary snapshots. Admission independently validates each source against
the actual destination and reuses the result within the lease attempt.
A withdrawn mapping makes a candidate unreachable. A missing mandatory
destination rejects admission and releases
the tentative lease. An unusable checkpoint releases its read pin and leaves
the original prefix loads intact. Reclaim and migration publish copies only
after validating every endpoint on the native ticket.

Remote region advertisements are cached per executing node. Delivery orders
a descriptor before dependent commands, but the asynchronous import may
still fail. A failed delivered move, remote load, handoff pull or reported
mapping failure invalidates the executor's descriptor cache before new
dispatches. The next command that needs a remote region carries its current
descriptor and peer address. Ticket and lease ownership checks keep stale
receipts from invalidating a replacement's cache.

The router rechecks the directory at admission. A small remote gain can
still supply the parent required for [publication](../concepts/prefix-caching.md#from-lookup-to-execution).
The built-in QoS policy prefers an eligible full path over a private fallback.
For a complete prefix shorter than `min_gather_tokens` (default 512), it
favors idle workspaces that already have the pages or can join their loads.
A custom placement rule supplies its own score. Zero disables the extra
locality preference. The threshold never shortens a page chain. The
[per-round byte budget](../concepts/quality-of-service.md#control-prefill-admission)
and an explicit policy cap still apply.

For concurrent cold branches the directory tracks one pending page per
producer lease within the physical domain. When the next missing page
matches a writer with a different final full-page key, the follower waits
for the shared parent. Each accepted seal range advances the claim.
Rejection or lease retirement removes it. A follower can run as soon as
the branches diverge. Waiting ends at the earlier of half the remaining queue budget at enqueue
or a cap that scales linearly from a 200 ms floor to one second at 65,536
shared tokens. Local-only retries
bypass the wait. Identical full-page chains may race and the first writer
wins. A timeout also permits this race. No pending page counts as a hit.

A queued soft pin and a lease protect different stages. The default `RouterConfig` allows up to 16,384
pinned pages across the queue and sets a 10-second pin lifetime. Once that lifetime expires the request
can still compete for admission. See [KV cache architecture](../architecture/kv-cache.md) for lease
ownership.

## Policy interfaces

The [`RouterPolicy` traits](../../crates/keel-router/src/policy.rs) separate model-specific decisions
from resource management.

| Trait | Decision |
| --- | --- |
| `PreprocessPolicy` | Locate a preprocessing worker using request hints and reported host load. |
| `PrefillPolicy` | Validate jobs, plan placement and prefix use, and provide worker directives. |
| `DecodePolicy` | Select a decoder or wait, optionally offloading to host. |
| `CachePolicy` | Choose physical load sources and propose reclamation. |
| `HandoffLeadPolicy` | Decide when to bind a decoder and how many full pages to transfer. |

Use `prepare_job` to validate the request before queue insertion. A planner may inspect
candidates several times before one succeeds. Resource projections are local to one plan.

### Request recovery

Use `Router::with_request_recovery` or `set_request_recovery` to install a
[`RequestRecoveryPolicy`](../../crates/keel-router/src/router/failure.rs). The
router withdraws every failed node in the batch before selecting a replacement.
The callback runs synchronously and receives the job, affected stage, failed node,
remaining cluster, accumulated queue wait and current retry count. Return
`view.offered` to accept the proposed retry or `RecoveryAction::Fail` to
decline. An action outside the offer fails the request. `DefaultRequestRecovery`
accepts each offer. Irrecoverable cases terminate without consulting a policy.

A lost vision placement can be prepared again while its inputs remain available.
An unsent Hybrid command can reenter the prefill queue through the same path as a
lost producer. The router discards the Hybrid retry input at transport acceptance.
If an unbound producer loses a remote fill source, its shared-load dependents
receive the failure immediately. A retry must wait for that producer's cancellation
acknowledgment before acquiring a fresh lease. The router rechecks cache hits
after the loss and carries forward the queue deadline and accounting identity.

A bound decoder may have received the commit directly. A queued retry after
producer loss waits for `PREPARATION_CANCELLED` on the exact decoder lease,
or proof that the preparation never entered the transport. A normal decoder
completion settles the original request. An error or loss of that decoder
terminates the request. The [transfer fences](../architecture/fault-tolerance.md)
also protect the physical allocations during recovery.

### Prefill service accounting

Each model and cache domain has its own [weighted service ledger](../../crates/keel-scheduling/src/service.rs).
Pools take turns using the router's dispatch budget. Inside each pool the next tier has the lowest
submitted plus forecast work divided by its share. Ties go to higher priority and then configuration
order. Worker reports and scheduling use physical work, independently of the cached tokens on the
response.

- `on_prefill_dispatched` reserves the first expected chunk for a lease after Link accepts
  `RUN_PREFILL`. For direct embedders, `take_actions` marks acceptance. Blocked sends hold the
  physical allocation and carry no service forecast until accepted.
- `on_prefill_service` receives increments of estimated submitted work in nanoseconds. Each
  registration starts a fresh replica ID and counter baseline. Draining or changing roles preserves
  that baseline. Within a registration, lower or duplicate samples cannot replay old work.
- Each increment settles the oldest outstanding estimates for that worker and group in lease order.
  The heartbeat identifies a group, so this assignment is approximate. The measured group total is
  independent of the order. The visible forecast per worker and group is capped at two batch budgets.
- `on_prefill_released` removes the unsettled portion of the lease when its Prefill slot is returned,
  including hybrid continuation, cancellation and rollback. Later reports still count submitted work.
  A transparent retry gets a fresh lease.

The tier policy builds a heap for each ready lane and extracts candidates as capacity permits.
The grouped queue uses the [bounded work and queue age](../concepts/quality-of-service.md#control-prefill-admission)
of the request. `GroupConfig::prefill_rank(work_ns, wait, step_ns)` takes
the pool's reference step duration in nanoseconds. Each dispatch supplies
one cost curve and a local share.

Managed placement policies can use `PrefillResources::incremental_prefill_min_pages`
with `PrefillPages::plan` to project the initial allocation and committed
footprint. The `request_workspace` callback records a target free page
count for the router's reclamation pass. It grants no lease.

### Cache usage and dispatch

`Router::with_usage_policy` installs a separate
[`UsagePolicy`](../../crates/keel-router/src/usage.rs). Its `preprocess_hint`
travels in `CLUSTER_INFO.key_hints.usage`. The router independently
resolves the physical namespace before queue insertion. The first successful
physical admission calls `stage` once with an immutable request and separately
owned optional reporting keys. Replica commands and the retained retry input
omit those keys and the billing identity.

Before sending `RUN_PREFILL`, the router reads the current history with
`observe` and computes the reported hit with `cached_tokens`. A full Link
queue delays the command without publishing history. A subsequent send
probes again, so concurrent requests see the order in which commands
actually enter the transport. A send failure or cancellation before
delivery releases staged data without granting a hit to the next request.

The first successful Link send calls `commit` exactly once. This point
means transport acceptance. A later failure or cancellation leaves the
prompt in history. Embedders driving the router directly accept delivery
when they call `take_actions`. Transparent retries re-evaluate the physical
match and the candidate snapshot with the first committed observation.

The router validates the terminating lease before calling `finish`. Only
a successful generation may supply continuation keys. [Cache usage
metrics](../reference/metrics.md) count tokens once, using the final
attempt of each successful logical request. When the number of continuation
keys disagrees with the confirmed output length, the router drops the
extension and still finishes the request. The router tracks up to 256
model, tier and domain combinations and one overflow group. Labels longer
than 128 bytes go directly to overflow. Individual partitions never appear
in metric labels. The stage, observe, commit and finish timings include
totals and maxima in nanoseconds. Their p50 and p99 values use nearest-rank
upper bounds from fixed power-of-two buckets, with zero for an empty sample.

The request hooks and `maintain` run on the router thread and must avoid
blocking I/O. A configured shutdown drain rejects new submissions, waits
for queues, leases and observations to clear, then hands the policy to the
shutdown thread. Only that thread calls `save_snapshot`. Without a usage
policy the router reports physical hits. [Model accounting](../concepts/prefix-caching.md#physical-isolation-and-logical-accounting)
does not alter submitted work or queue charges.

The optional `ResourcePolicy` proposes admission limits and role operations across replicas. The router
validates each action separately. Other actions can succeed even if a stale generation invalidates one
proposal. Installing the simpler `ReplicaRolePolicy` replaces resource planning.

## Native handoff cancellation

The router checks a pending transfer's endpoint and command again at
delivery. A stale queued transfer cannot run after its transaction was
retired or quarantined. Before activation, cancellation unwinds held
grants with `Abort`. After confirmed activation, even a decoder that
declines the request must release the committed grant with `Release`.
An ambiguous activation or failed release quarantines both endpoints.
See [transfer and handoff](../architecture/engine-contract.md#transfer-and-handoff).

## Polling and backpressure

[`RouterSource`](../../crates/keel-router/src/runtime.rs) registers the endpoint's wait descriptor with
the runtime. A scheduling turn handles input, advances scheduling and cache maintenance, synchronizes
the chunk directory, and flushes actions.

| Budget per turn | Default runtime source | Synchronous `RouterEndpoint::poll` |
| --- | ---: | ---: |
| Incoming messages | 64 | 256 |
| Decode candidates | 32 | 256 |
| Expired Prefill queue pins | 64 | 64 |
| Pending lead bindings | 8 | 8 |
| Prefill proposals examined | 16 | 256 |
| Management operations revisited | 32 | 32 |
| Outgoing actions examined | 64 | 256 |

The receive phase also yields after its incoming-message budget (64 messages
by default for the runtime source, and 256 for synchronous
`RouterEndpoint::poll`) or 2 ms. A single handler or policy decision can
exceed the time budget. The runtime charges work as each phase proceeds. Limiting incoming work leaves
time to dispatch and flush under sustained traffic.

The router skips expired [local RPCs](link.md) before dispatch. It still handles
`CHUNK_UNREGISTER` because a departing worker can close its endpoint immediately.
The endpoint releases expired prefix pins oldest first and requests another
turn when the shared budget or the per-turn limit leaves overdue pins.
A standalone `Router::step` releases all due pins.

Each domain projection, pending lead pass and Prefill dispatch pass counts
compatible waiting handoffs once per decoder up to its free slot count.
The router checks current capacity at each decision and rescans when an
increase makes a truncated count inconclusive. Counts expire at the end
of the phase, before the next change to the Decode queue or topology.

Pending bindings rotate through a fixed snapshot of request IDs. A producer
with an existing binding can continue transferring newly ready pages.

Each turn coalesces reclaim requests by pool and kind and runs global
maintenance at most once. A pass without progress sets a 50 ms retry deadline.
A change in capacity or the release epoch can invalidate the pause early.
Input, synchronous relief and retry expiry also wake partially scanned queues
so waiters behind the cursor get another turn. See [reclaim](pages.md#reclaim-and-evacuation).

When a prefill placement fails for lack of resources, the router can
examine other jobs before retrying it. The sweep stops at the queue
position recorded when the job was deferred. New arrivals and requeued
jobs enter the next sweep. Continuous arrivals cannot postpone the
retry by moving that boundary. The router still checks current capacity
and policy eligibility on each turn.

A decode sweep retains per-tier queue cursors across turns and recomputes candidate eligibility, compatibility, and free slots before dispatch. An idle
sweep can finish without polling continuously. A full Link queue blocks later actions for the same
destination in order. Other destinations can continue. The router retries on `Incoming::SendReady` with
a 1 ms fallback timer.

When driving `poll_budgeted` directly, schedule another turn if `RouterProgress.more` is true.
Otherwise wait for input or the reported deadline. This deadline accounts for pending timers such as
queue expiration, heartbeats, pin expiry, and send retries.

See [scheduling](../architecture/scheduling.md) for the placement sequence and
[runtime progress tests](../../crates/keel-router/tests/runtime_progress.rs) for examples.
