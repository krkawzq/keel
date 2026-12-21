# Execution model

A deployment can place several logical roles in the same process. To estimate
resource use, count event loops, CPU workers, replica workspaces, and engine
ranks separately.

## Process boundaries

| Launch mode | Rust process | Engine boundary |
| --- | --- | --- |
| `all-in-one` | Gateway, preprocessing, router, and local node services | Separate prefill and decode groups by default, or one hybrid group |
| `master` | Router, administration, optional dashboard and embedded gateway | Assigns workloads to nodes |
| `node` | Node agent, assigned replica wrappers, optional preprocessing | One local session per coordinator, plus assigned execution members |
| `gateway` | HTTP listener, response routing, optional preprocessing | Submits requests through the router |

A real engine can coordinate several tensor-parallel ranks. Tensor parallelism
(TP) divides one replica across devices. Replication adds independent queues
and workspaces. For example, two TP4 replicas require two disjoint groups of
four GPUs. Running two such groups **per stage** for separate prefill and
decode requires four groups. Check the model adapter's execution
constraints before choosing widths.

## Replicas and execution groups

A replica owns one request queue, one capacity limit and one output path.
Its [execution group](../../crates/keel-router/src/topology.rs) maps ranks to
members. Each member runs on one node instance and owns a local list of
devices. A node can host members from several groups. Device IDs are local
to that node. Member zero coordinates the group. A host running only
non-coordinator members can register with zero serving endpoints.

The rank lists determine the size of the world. A collective is an ordered
subset of that world. Several collectives can overlap. Tensor, pipeline,
decode context and adapter-defined dimensions describe execution and
performance. The adapter verifies their relationship to the actual rank
and device lists. A native scheduler can expose one IPC participant while
its internal executor spans several hosts. A state kind can also occupy
only a subset of the ranks.

Choose the [placement](../reference/configuration.md) and the
[engine](../development/implementing-an-engine.md) independently.
The bundled adapter for step execution requires local tensor parallelism.
The native vLLM adapter uses a distributed multiprocessing executor
with private KV. The distributed CPU mock exercises Step coordination and
leaves the physical workspace on the coordinator. An adapter publishing
remote shards must supply its own rank bindings, transport descriptors and
[layout conversions](kv-cache.md#planning-and-executing-copies).

The router [reserves and activates members together](node-management.md#distributed-execution-groups).
Engine rendezvous and model collectives stay outside the router loop.
A single member runs through the ordinary local path without an additional
process or a network barrier. All cooperating processes must agree on the
assignment and registration schemas. Deploy matching binaries together.

## Event loops and CPU work

The [runtime](../components/runtime.md) polls I/O, timers, futures, and
component sources. A callback consumes bounded work and returns control to
the loop. A source that shares a loop with the router can delay admission
when it blocks. The [thread pool](../components/thread-pool.md) handles CPU
tasks such as tokenization, image decoding, and output parsing. A worker
thread is independent of a replica or a TP rank.

The [managed master](../../crates/keel-serving/src/serving/master.rs)
runs `master-cluster`, `router-loop`, `master-admin`, and one or more embedded
gateway HTTP loops (defaulting to `(cpus / 2).clamp(2, 8)` workers when
`[gateway].enabled = true` and `[gateway].http_workers` is omitted). Each loop
has its own thread in the master CPU set when topology affinity is enabled.

| Loop | Work |
| --- | --- |
| `master-cluster` | Link I/O and optional embedded preprocessing coordination |
| `router-loop` | Request placement, scheduling and router control |
| `master-http` / `master-http-0..N` | Embedded gateway, response mux, readiness probe and client writes |
| `master-admin` | Administration, metrics snapshots and the optional read-only dashboard |

With `[gateway].http_workers = N` (or the default when N > 1), the master
spawns `master-http-0` through `master-http-(N-1)` (or a single `master-http`
when N = 1). With `workers > 1`, each worker binds a Linux `SO_REUSEPORT`
socket; with a single worker the master uses an ordinary TCP listener. Each
loop owns a Link endpoint, a request ID generator, a route probe and a response
mux. Worker zero resolves port zero before the others bind.
The kernel distributes connections and each connection stays on its accepting
loop for its lifetime. The workers share admission, connection and request
limits, live HTTP settings and delivery metrics. The master signals every
listener before waiting for the group to drain against a common deadline.

The admin loop stays separate when the gateway is disabled or the router
[shares the cluster loop](../reference/configuration.md#process-environment).
During shutdown the gateway drains first. The master then stops the admin
listeners while the router and Link are still available for outstanding RPCs.

The node drives its local replicas and their shared transfer infrastructure.
For two or more managed step replicas a private pool has one worker per
replica. Each managed poll round runs disjoint step drivers concurrently, with
at most 64 completion records per driver. Each step driver can submit its next
step during the round. The node waits for the round to join before processing
notices, recovery or mapping changes. A slow poll can still delay the next
round. Single-replica managed polling stays inline. Native request drivers are
polled sequentially with the remaining phase budget.

After engine polling, one outbound pass ingests up to 512 frames and visits
up to 128 streams in FIFO rotation, sending at most eight frames per visit.
Budget exhaustion schedules immediate continuation. After a sweep, blocked
streams wait for Link credit, route retry or new output. A credit notification
restarts the sweep from the current cursor so earlier writers are revisited.

Each replica tracks the order of submitted steps and associates results with
the original members. An engine may reorder device work internally while
preserving these associations. A completion can make another step runnable
without invoking the cluster scheduler.

## Independent limits

- Admission consumes cluster reservations, physical pages, and sequence slots.
- A step consumes a batch token budget and one submission position. A speculative
  verify step can require several rows per member.
- Encoded output consumes bounded queue space until the gateway can accept it.
  Producers count frames under their shard lock and wake the consumer on the
  transition from empty to nonempty. The master repolls a partial sweep while
  queued frames remain.

Increasing one limit does not remove the others. Compare
[scheduling](scheduling.md), [KV ownership](kv-cache.md), and
[performance tuning](../operations/performance-tuning.md) when a replica has
idle compute despite a long queue.
