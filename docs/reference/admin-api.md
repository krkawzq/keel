# Administration HTTP API

The embedded master reports its process identity as the decimal string
`master_epoch` in `GET /admin/v1/runtime`. The `handoff_waiting` boolean
marks a passive target awaiting the optional [start file](../operations/master-handoff.md).
This endpoint remains available while ordinary scheduling is paused.
`handoff_inherited_requests` counts active requests in the verified image
at the last successful takeover, before buffered completions are replayed.
It stays fixed even if a short stream finishes before the first readiness probe.

The managed master serves JSON on `cluster.admin_bind` (default
`127.0.0.1:19080`). Restrict access to trusted operators. The optional
[dashboard](../operations/monitoring.md) exposes a small read-only subset.
The gateway handles [inference requests](http-api.md) on another listener.
The admin listener accepts a content length or a single chunked transfer
encoding. Conflicting framing returns 400. Headers and chunk trailers
each have a 64 KiB limit and exceeding it returns 431. Headers, body and
trailers share a 30-second deadline. A timeout returns 408 and closes
the connection. A continuously readable upload yields to other tasks after
32 buffer refills or 256 chunk-size and trailer lines, whichever comes first.
Send named JSON objects for replica role and resource changes, loan
previews and loan submissions. Positional arrays return 400.

## Runtime settings

The managed admin listener provides GET and PATCH on /admin/v1/runtime,
GET on /admin/v1/runtime/nodes and POST operations for validation, rollback,
reset and node assignment previews. See [runtime configuration](../operations/runtime-configuration.md)
for request bodies, revision conflicts, delivery acknowledgments and fixed settings.

## Read requests

All paths below use GET. Percent-encode a worker or node name as one path
segment. A numeric node target selects its unsigned ID.

| Path | Result |
| --- | --- |
| `/health` | `{"status":"ok"}` from the listener |
| `/admin/v1/cluster`, `/admin/v1/nodes` | Cluster snapshot with queues, group load, [placement statistics](metrics.md#prefill-planning), [cache usage and history](metrics.md#kv-cache-accounting), and nodes with nested replicas |
| `/admin/v1/cluster?view=summary` | Cluster snapshot with each replica's `execution` set to null and an additional [fleet inventory](#fleet-inventory). Use this exact query for periodic monitoring. Fetch the full cluster for engine registrations. |
| `/admin/v1/nodes/{node}` | One node by name or ID |
| `/admin/v1/nodes/{node}/health` | Health and admission state |
| `/admin/v1/nodes/{node}/dependencies` | Work and resources associated with this node, including `execution_groups` for managed placements. `regions` includes physical shard dependencies registered by other coordinators. `busy_regions` lists region IDs with outstanding directory transfers or readers, even if the request count is zero |
| `/admin/v1/operations`, `/admin/v1/operations/{id}` | Recent management operations or one operation |
| `/admin/v1/migrations` | Migration records |
| `/admin/v1/retired-nodes` | Retired instances, failure causes, `late_stop_ack` and [outstanding I/O](../architecture/fault-tolerance.md#tracking-physical-retirement) |
| `/admin/v1/runtime/hooks` | [Hook delivery status](hooks.md#delivery-and-monitoring), local attempts and worker summaries |
| `/admin/v1/events` | A journal page or a [live event stream](#watch-cluster-events) |
| `/admin/v1/delivery` | [Delivery metrics](metrics.md) or 404 without an attached local gateway |
| `/admin/v1/chunk-cache` | Directory and worker snapshot |
| `/admin/v1/chunk-cache/workers` | Worker list |
| `/admin/v1/chunk-cache/workers/{name}` | One worker by process name |

Each admin or dashboard listener admits up to four concurrent cluster,
node-list, single-node and chunk-cache snapshot reads in total. A read holds
its slot through the response write. Excess reads receive HTTP 429 and the
connection closes. Back off before retrying. The listeners have independent
budgets. Health checks and management commands do not consume these slots.
Each admitted cluster read asks the router for a fresh snapshot.

## Observability

The master is the only process with a history backend. Use its admin listener
for reads and temporary overrides. If enabled, the read-only console listener
also serves the GET routes below. Restrict **both** listeners to trusted
operators. Even without request content, records can reveal model names,
request IDs, cluster topology, resource pressure and timing.

| Route | Result |
| --- | --- |
| `GET /admin/v1/observability` | Recorder state, effective settings and `history_enabled`. An attached backend adds queue and error statistics in `history` |
| `GET /metrics` | Prometheus text exposition |
| `GET /admin/v1/requests` | Terminal HTTP summaries, newest first |
| `GET /admin/v1/requests?active=true` | In-flight requests, newest start first. Progress fields reflect the latest available report |
| `GET /admin/v1/requests/{request_id}` | Retained events for a 32-digit hexadecimal Keel request ID, oldest first |
| `GET /admin/v1/logs` | Recorded events, newest first |
| `GET /admin/v1/incidents` | Warnings, errors and detected slow or stalled requests, newest first |

### Search records

Requests, logs and incidents return `{"records":[], "truncated":false, "source":"memory"}`
when the local query matches nothing. A record has a Unix timestamp in
`timestamp_us`, `source`, `instance`, `sequence`, `component`, `event`, `level`,
`request_id`, `req_id` and an event-specific `fields` object. Request identifiers
are strings. A missing association is an empty string. Use `X-Request-Id`
from the inference response to look up a request. A trace can be incomplete
because of sampling, delivery delays or eviction. Check the recorder's drop
and queue counters when diagnosing gaps.

| Parameter | Meaning |
| --- | --- |
| `source` | `memory` (default) for live and recent records, `history` for persisted records. The default never issues a database query |
| `limit` | 1–1,000, default 100. `truncated` reports additional matches beyond this page |
| `since_us`, `before_us` | Inclusive start and exclusive end in Unix microseconds. Zero leaves that bound open |
| `model`, `tier`, `stage`, `outcome` | Exact event-field matches. Events missing the field are excluded |
| `request_id`, `component`, `event`, `level` | Exact record matches. Omit `request_id` when already specified in the path |
| `active` | `true` or `false` on the requests list. Active rows require memory |
| `node`, `stalled_for_us` | Active rows only. Match a reported node, prefill node or decode node and a minimum time since last progress |

URL-encode filter values and specify each parameter once. A decoded value is
limited to 128 bytes. The query string can contain up to 4,096 bytes. An
invalid request returns 400. A disabled history backend returns 404 when
selected. Concurrent read limits return 429, unavailable workers or storage
return 503 and query deadlines return 504. History reads have an independent
concurrency budget so live inspection remains available during a storage fault.

```sh
curl "$ADMIN/admin/v1/requests?active=true&stalled_for_us=3000000"
curl "$ADMIN/admin/v1/requests/$REQUEST_ID?source=history&limit=500"
curl "$ADMIN/admin/v1/logs?component=router&level=warn"
```

### Request evidence and reports

Use the opaque `next_cursor` from a truncated page as `cursor` on the next GET.
Keep the same source, filters and view. The exclusive key combines timestamp,
sequence and process instance. Detail moves forward, lists move backward.
Concurrent inserts and retention can change the set between reads.

Detail returns a `coverage` object with `has_start`, `has_terminal`,
`has_execution`, `has_parser_error`, `missing_start` and nullable `sampled`.
These describe the returned page. Filtering, pagination, sampling, expiry
and delayed reporting can all hide evidence. In memory, the recorder joins
recent events, retained incidents and the compact terminal (including
the protected exceptional set) by instance and
sequence. The optional top-level `active` snapshot can advance independently.
History reads use the events stored at export time. A late worker event can
enrich the in-memory terminal after its original export. Consult the full
historical detail for late receipts.

Additional exact filters are `surface`, `error_code`, `parser_code`,
`http_status`, `replica`, `prefill_node`, `decode_node`, `runtime_revision`,
`retry` and `frontier_hit`. Use lowercase boolean values for the last two.
Inclusive numeric thresholds are `min_ttft_us`, `min_output_gap_us`
(longest visible gap), `min_output_tail_us` and `min_prompt_tokens`.
Missing fields do not match. The built-in ClickHouse adapter filters the
sanitized payload and accepts the same cursor. Custom backends must apply
the additional `Query` fields when implementing these reads.

All report endpoints below are read-only and use master memory. They share
two report slots, independent of the local event and history read slots.
They reject `source=history`. Standard time bounds apply in microseconds.

| GET under `/admin/v1/` | Returned evidence |
| --- | --- |
| `series` | `instance`, `now_us`, `bucket_seconds` and ascending `points` by minute start. Accepts time bounds only. |
| `requests/stats`, `cache/stats` | Two views of the same retained HTTP cohort. Return `oldest_us`, `total`, `groups`, `group_overflow` and `unaligned`. Filters apply before aggregation. The aggregate covers all matches regardless of page size. |
| `incidents/groups` | One row per affected request with `event_count` and merged error fields. Unassociated events stay separate. |
| `scheduler/decisions` | Selected costs, sampled candidate ranks and exclusions, queue blockers and retries |
| `scheduler/rebalances` | Domain demand, worker constraints, proposed and acknowledged changes, recovery and capacity events |
| `transfers` | Asynchronous KV moves, handoff receipts, failures and timeouts |
| `engines/steps` | Sampled host tickets and slow steps. A representative request can share its batch with other requests. |
| `runtime/changes` | Startup identity, applied revisions and allowlisted configuration differences |

The last six endpoints use the event page format. The two aggregate endpoints
group by tier, surface, parser category, Frontier source, output length band,
model, Decode node and revision. After 512 groups, additional combinations
share one overflow row. Counters and timing semantics are described in
[request diagnostics](../operations/observability.md#diagnostic-summaries).

```sh
curl "$ADMIN/admin/v1/requests?retry=true&min_ttft_us=1000000"
curl "$ADMIN/admin/v1/requests/stats?tier=interactive"
curl "$ADMIN/admin/v1/incidents/groups?limit=25"
curl "$ADMIN/admin/v1/series"
```

### Temporary overrides

`PATCH /admin/v1/observability` accepts a JSON object of up to 2,048 bytes.
Each submission replaces the current override. Send `{}` to restore configured
defaults immediately. A successful change returns `{"ok":true}`. Inspect the
GET route to confirm the effective settings. The read-only listener rejects
changes with 405.

```json
{"level":"debug","component":"router","sample_ratio":0.1,"duration_secs":300}
```

Choose a `level` from `trace`, `debug`, `info`, `warn` or `error`. Supplying
`component` scopes the level to that component. The optional `sample_ratio`
applies globally and ranges from 0 to 1. Supply a Keel `request_id` to force
sampling for a specific request. An override affects subsequent observations.
It expires after `duration_secs` (1–86,400 seconds, default 300).

## Node operations

Read `GET /admin/v1/cluster` before selecting a target. A node's `state` reports
connectivity, workload status, admission, health and blockers, and `local`
identifies registrations hosted inside the master/router process (such as the
master's embedded preprocessing worker). Use `node_id` to
address one instance. For conditional changes, send the snapshot's `epoch`,
`nodes[].incarnation` and `nodes[].assignment_generation` as `expected_epoch`,
`expected_incarnation` and `expected_generation` in the JSON body. Preserve
the full 64-bit incarnation value. The server also accepts its decimal string.

Each managed node lists its local `members`. The records include the
execution group name, epoch, endpoint, member index, coordinator node,
parallel dimensions, ranks and devices. They omit engine configuration
payloads, peer addresses and transport descriptors. Count logical capacity
at the coordinator only. A retained assignment on a stopped node describes
its restart plan. Check the node lifecycle before treating a member as live.

A client can include a unique string `request_id` to retry the same command
after a lost response while the master retains the operation record. Keep
the target, conditions and arguments unchanged.
Read the latest snapshot again after an epoch change or a conflict.

Append the suffix to `/admin/v1/nodes/{node}`.

| Method | Suffix | Effect |
| --- | --- | --- |
| POST | `/cordon` | Block new placement while existing requests continue |
| POST | `/resume` | Restore admission on an eligible running workload |
| POST | `/pause` | Wait for computation to finish and retain the workload. Set `scope` to `compute` or `all` to include cache access |
| POST | `/drain/preview` | Inspect a drain plan without reserving resources |
| POST | `/drain` | Drain toward a specified target |
| POST | `/stop-workload` | Stop the assignment and keep the agent available |
| POST | `/start-workload` | Start a workload. An explicit `assignment` holds a complete `NodeAssignment` |
| POST | `/restart-workload` | Drain and restart the workload |
| POST | `/shutdown` | Drain and request agent shutdown |
| POST | `/migrate-kv` | Start a [migration](#cache-migration) with a nested `migration` object |
| DELETE | Empty | Deregister the node |

### Drain settings

A drain preview includes `affected_nodes` and the remaining managed prefill,
decode, vision and preprocessing counts. A distributed workload stop applies
to the [full set of dependent agents](../architecture/node-management.md#distributed-execution-groups).
The migration estimate covers only the queried node. Inspect `lost_routes` for model or tier coverage and `blockers` for
operation conflicts and cache constraints. Counts and capacity estimates
reflect the current snapshot and do not reserve resources.

Use the same settings for preview and execution. For example, to wait up to
five minutes for ordinary work and evacuate local KV before stopping a workload,
send this body to `POST /admin/v1/nodes/node-a/drain`.

```json
{
  "request_id": "maintenance-node-a-1",
  "target": "workload-stopped",
  "requests": "finish",
  "cache": "evacuate",
  "migration": {"max_tier": "host_pool", "skip_shared_storage": true},
  "timeout_ms": 300000,
  "on_timeout": "keep-waiting"
}
```

- `target` selects `paused`, `workload-stopped` (default), `node-shutdown`,
  `deregistered`, or `restart` (equivalent to `restart-workload`, requiring an
  existing assignment; the `admin drain` CLI exposes the first four targets and
  provides `restart-workload` as a separate subcommand).
- `requests` selects `finish` or `cancel`. Cancellation can interrupt streams
  immediately.
- `cache` selects `retain`, `evacuate` or `discard`. `retain` is accepted only
  with `target: paused` (which requires a running workload), and `discard` is
  rejected for `target: paused`. Only selected cache tiers participate in
  evacuation.
- `timeout_ms` sets the deadline. `on_timeout` selects `keep-waiting`,
  `abort` or `force`. With `keep-waiting`, a blocked drain continues after
  the deadline. A forced drain can interrupt streams and lose cache data.
  [I/O fences](../architecture/fault-tolerance.md) still govern memory reuse.

### Cache migration

Use `POST /admin/v1/migrations/preview` to inspect a plan and
`POST /admin/v1/migrations` to launch it. Both accept a source `node` and
a `migration` object. For example, this request copies eligible data to node 7.

```json
{
  "node": "node-a",
  "migration": {
    "mode": "copy",
    "target_node": 7,
    "max_tier": "host_pool",
    "max_in_flight_batches": 2,
    "max_slots_per_batch": 32
  }
}
```

| Migration field | Meaning |
| --- | --- |
| `mode` | `copy` retains the source. `move` releases the source after successful publication. `evacuate` drains the selected regions and is required for planned evacuation |
| `source_replica`, `source_pool`, `source_region` | Numeric selectors intersect within the source node |
| `max_tier` | `none`, `gpu`, `host_local`, `host_pool` or `storage:<priority>` |
| `skip_shared_storage` | Skip shared storage when true |
| `target_policy` | `auto_fallback` or `explicit:<tier>` |
| `target_node`, `target_pool` | Numeric destination constraints |
| `max_in_flight_batches`, `max_slots_per_batch` | Batch concurrency and size |
| `max_in_flight_bytes`, `max_batch_bytes`, `bandwidth_bytes_per_sec` | Payload budgets for the operation |

See [KV cache](../architecture/kv-cache.md) for eligibility, transfer
completion and publication. Available capacity can change after a preview.

### Follow or cancel an operation

An accepted command returns HTTP 202 and an operation object. Read
`GET /admin/v1/operations/{id}` and check the operation's `epoch`, `node_id`,
`incarnation`, `state`, `phase` and `detail`. States `Pending`, `Running`,
`Blocked` and `Cancelling` can still change. Terminal states are `Succeeded`,
`Failed`, `Cancelled` and `TimedOut`. Inspect `active_requests` and
`kv_migration` for work that is still draining.

Use `DELETE /admin/v1/operations/{id}` to request cancellation while the
operation is reversible. Already issued transfers still have to settle.
The [administration guide](../operations/administration.md) describes the
corresponding CLI workflows.

## Fleet inventory

The summary's `fleet` object describes the same router observation as
`nodes` and `cache_pools`. The regular cluster and node responses retain
their full engine registrations and omit this projection.

| Field | Interpretation |
| --- | --- |
| `hosts` | Join `node` to `node_id`. Heartbeat age is in milliseconds at snapshot time. CPU, GPU, host memory, host KV budget and RDMA inventory describe registered hardware. Some deployments omit inventory. |
| `placements` | Join `replica` to `replica_id`. Includes workspace pool, policy coverage, pending target tier and proposal reason. The serving tier stays authoritative until acknowledgment. |
| `policy` | Optional tier-aware planner rules, including effective batch defaults, borrowing selectors, floors, limits and timing. Custom planners can omit this section. |
| `regions` | Registered KV region IDs, owner, tier, scope, kind, slot geometry, export count, draining flag and per-pool shares. Each share reports occupied and free slots. Unknown occupancy is null. |
| `frontiers` | Dedicated registrations with region IDs, group size, allocated bytes, capacity, free groups and write eligibility. Failed pools have an unknown free count. |

The full response exposes tier policy under `qos`. The summary puts it
under `fleet.policy`. Read `elastic.mode`, the two order lists and
`elastic.pools[]` for [elastic loans](../components/qos.md#elastic-loans).
Join pool `members`, `pending`, `candidate`, loan `replica` and the values in
`occupied_slots` to replica IDs. Slot keys are zero-based. A proposed
`projected_slot` can exist before an ACK or in observe mode. Inspect
`last_elastic_decision` and `veto_reasons` together. Loan `lent_at_ms`,
`last_loan_ack_ms` and `last_return_ms` use milliseconds from the pool's
first elastic sample on the router's monotonic clock. A placement discovered
on a snapshot uses the discovery time for `lent_at_ms` and leaves the ACK
timestamp unchanged. Membership includes registered replicas that are
temporarily unavailable. Use the replica health and drain fields to identify
serving capacity. A pool with pending or acknowledged loans remains visible
when the effective mode is `off`.

For fixed layouts, `slot_bytes` sums registered payload parts across the
materialized ranks. It excludes alignment, allocator and filesystem overhead.
Missing geometry and alternate rank groups yield null. For variable arenas use
`arena_capacity_bytes` and `arena_reserved_bytes`. A shared region contributes
its capacity once. Frontier groups span several regions, so account their
allocation separately using `frontiers[].allocated_bytes`. The response omits
raw transport descriptors, device identifiers and deployment template bodies.

## Watch cluster events

Start with a cluster snapshot and use its `epoch` and `sequence` as the cursor
for `GET /admin/v1/events?epoch={epoch}&after={sequence}`. The default JSON
response contains `epoch`, `sequence`, `reset` and an `events` array.
A page holds at most 128 events. Without `after` the first request reads the
most recent page. Advance `after` to the last processed event sequence.
If `reset` is true,
fetch a new snapshot and restart from its cursor. The journal is bounded and
a master restart establishes a new epoch. Each event carries the node ID,
incarnation, assignment generation, optional operation ID, kind and timestamp.

For a continuous watch send `Accept: text/event-stream`. Each SSE message
contains one JSON event with ID `{epoch}:{sequence}`. On reconnect,
`Last-Event-ID` takes precedence over the URL cursor. Idle connections receive
periodic comment frames. A named `reset` event clears the cursor and ends the
stream. Close the old EventSource, fetch a fresh cluster snapshot and reconnect
with the new cursor. A slow reader can fall behind the journal and receive this
same reset signal.

```sh
curl -N -H 'Accept: text/event-stream' http://127.0.0.1:19080/admin/v1/events
```

## Elastic loan operations

Use the trusted administration listener. Read the current role generation
from cluster status and choose a donor. The following body lends a decoder
to Prefill. For a producer loan use `"role": "Decode"` and a nonempty tier.

```json
{"operation_id":"shift-17","replica_id":4,"expected_generation":6,"role":"Prefill","tier":null}
```

| Request | Result |
| --- | --- |
| `POST /admin/v1/loans/preview` | Returns donor, target, vetoes, projected sequence count, remaining physical seats and configured floors. The operation ID is optional. No resource is reserved. |
| `POST /admin/v1/loans` | Revalidates the body on the Router owner loop. Returns 202 on acceptance and 200 for a matching retry. A conflicting ID, generation or placement returns 409. |
| `GET /admin/v1/loans` | Lists operations in the in-memory journal, including active obligations and up to 128 recent outcomes. |
| `GET /admin/v1/loans/{id}` | Returns the request, base placement, stage, role generation, elapsed milliseconds, active and moving counts and current barrier. Unknown IDs return 404. |
| `POST /admin/v1/loans/{id}/recall` | Returns an active borrower to the recorded placement. Returns 409 while the loan is pending or after another owner changed its placement. A duplicate recall returns status. |

Choose an ID of 1 to 96 ASCII letters, digits, dots, hyphens or underscores.
The name `preview` and the `auto-` prefix are reserved. Retry protection lasts
while the journal entry is retained. A preview cannot attest to engine or
writer readiness. An accepted loan may wait for ordinary drain if the
[transfer requirements](../components/qos.md#live-request-transfer) fail.
A donor must be at its base placement and have generation space for the
loan and its recall. The journal reconciles role acknowledgements from
both APIs. Explicitly adopting the borrowed placement closes the operation
as `adopted`. Losing the donor incarnation ends its outstanding operation as
`failed`. The ordinary replica role endpoint retains its independent restart option.

## Replica operations

Each entry in `nodes[].replicas[]` (from `GET /admin/v1/cluster`) includes
`replica_epoch` and `health_state` (`Online`, `Recovering`, or `Quarantined`
with explicit `reason`, `failures_in_window`, and `hardware_fault`).

The role and resource POST endpoints use the target `replica_id` and require the
current `role_generation` as `expected_generation`. Read these values together
from `nodes[].replicas[]` before submitting a change.

- `POST /admin/v1/replicas/role` takes `role` (`Prefill`, `Decode`, or `Hybrid`),
  `tier` for decode-capable roles, and a `restart` flag. Same-engine
  `Decode -> Decode` tier switches (`restart: false`) apply in place without
  draining active sequences to zero.
- `POST /admin/v1/replicas/resource` accepts `locked`, a replacement `limits`
  object with `prefill`, `decode`, and `prefill_pages`, or `clear_limits`.
  The page limit uses [incremental producer pages](../concepts/quality-of-service.md#control-prefill-admission).
  A manual zero limit closes admission.
  Use zero to suspend admission in one dimension.
  `locked` sets both automatic movement locks. The optional `role_locked`
  (P/D) and `tier_locked` (Decode tier) fields override their respective
  locks in the same request. `preemptible: false` prevents new automatic
  loans while still permitting returns to the base placement.
  `adopt_current: true` makes the acknowledged role and tier the new base.
  Updates to a switching replica are rejected. Manual admission limits
  also block both kinds of automatic movement until cleared.
- `POST /admin/v1/replicas/{id}/recover` clears a replica's sliding-window
  circuit breaker and dispatches `RECOVER_REPLICA` to its active node. Accepts
  an optional JSON body `{"force_cold": false}` (setting `force_cold: true`
  forces a Tier-2 cold rebuild with fresh GPU KV allocations; see
  [fault tolerance](../architecture/fault-tolerance.md#engine-recovery-within-a-node)).
  CLI equivalent: `<binary> admin recover <replica> [--force-cold]`.

In `GET /admin/v1/cluster`, each entry in `nodes[].replicas[]` exposes live
tier-preemption state: `home_tier` (original registration), `resource.base_role`
and `resource.base_tier` (automatic return destination), `tier` (current serving
tier), `preempted` (a Decode replica serving a different tier from its assigned
Decode base), `resource.locked` (both locks set),
`decode_batch_limit` (effective per-replica Decode admission limit, reflecting
`preempt_batch` vs expanded `queue_batch`), `draining_other_tier_seqs` (active
Decode leases from other tiers, including [shared slots](../concepts/quality-of-service.md#share-decode-slots)
and sequences finishing after a tier switch),
`decoded_tokens` (cumulative tokens emitted by Decode and SpecVerify batches on
the replica), and `resource.active_decodes_by_tier` (reservations, transfers
and active generation grouped by request tier). Group capacity belongs to
the serving tier. A guest lease contributes to its originating group's
active count without adding a second copy of the owner's capacity.

## Responses

Replica changes return `ok` and a message. Check the latest snapshot for the
applied role or limits. Invalid input yields 400, missing targets or endpoints
404, and rejected operations with a known node 409. Unsupported methods return
405 on listener, `/health`, delivery, chunk-cache, cluster, observability,
replica, and loan endpoints; unsupported method/path combinations on management
routes (`/admin/v1/nodes/{node}/...`, `/operations`, `/events`,
`/retired-nodes`, `/migrations`) return 404. An unavailable router returns 503
and a router RPC timeout returns 504. Read the state before retrying a mutation.

See the [HTTP dispatcher](../../crates/keel-gateway/src/admin.rs) and
[control messages](../../crates/keel-router/src/wire.rs) for exact payloads.
