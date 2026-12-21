# Two-cluster rollout for incompatible releases

Use this alternative only when the releases cannot negotiate a
[single-cluster master handoff](master-handoff.md). It requires enough
capacity for independent scheduling on both sides.

**Proposal.** The handoff controller, ownership records, traffic controls
and warm rebind described here are proposed interfaces. The current
[deployment](../operations/deployment.md) starts a master and managed
nodes, with one router per master.

## Decision

Start the next master B on a different host while A serves requests.
Give them independent router epochs, gateways and transport namespaces.
Move the right to run a workload one drained placement at a time. Move
new HTTP requests by model and tier as B gains capacity. Finally transfer
the default control endpoint and retire A. At every instant each device,
exported region and accepted request has at most one serving owner.

This supports planned upgrades across incompatible control protocols.
Availability depends on spare capacity *during* each move. An application
process can be replaced inside an existing allocation. Active streams
finish at their original gateway. The first version reloads model workers
and starts their physical cache cold. It provides neither transparent
crash failover nor a fixed bound on how long an existing stream may run.

```mermaid
flowchart LR
  I[Stable HTTP ingress] -->|existing streams and remaining share| A[Gateway A and router A]
  I -->|probed routes only| B[Gateway B and router B]
  A --> X[Old release workers]
  B --> Y[New release workers]
  C[Upgrade controller] -.-> I
  C -.-> A
  C -.-> B
  C -.-> S[Per-host supervisors]
  C <--> J[Durable ownership records]
```

## Existing boundaries

* The [master launcher](../../crates/keel-serving/src/serving/master.rs)
  creates its own router, gateway bridges, response muxes and optional
  preprocessing worker. Shutdown drains HTTP and then closes Link.
  Keep A alive until the last stream and cleanup have completed.
* The [node launcher](../../crates/keel-serving/src/serving/node.rs)
  dials a configured master. A [managed session](../components/node.md#managed-sessions-and-maintenance)
  binds authority to a specific endpoint, session and generation.
  [Losing the router](../../crates/keel-node/src/master/control.rs)
  can fence network KV. A DNS change or an ordinary reconnect cannot
  transfer ownership of a live worker.
* The [wire protocol](../protocols/control-plane.md) assumes matching
  layouts. Keep Link, engine IPC, response streams and KV transfers within
  each release. Use a common HTTP contract and version-specific adapters
  for the two administration APIs.
* A [router epoch](../../crates/keel-router/src/router/lifecycle/journal.rs)
  identifies a process. It is random and its event log is bounded.
  Use a separate durable, increasing ownership generation. Never elect a
  winner by comparing epochs or replay the event log as a state snapshot.
* A [page snapshot](../../crates/keel-pages/src/directory/snapshot.rs)
  requires quiescence and describes persistent owners. It cannot recreate
  live readers, GPU allocations, grants, in-flight operations or sockets.

## Controller and ownership

Keep the controller outside both masters. Provide release-specific admin,
supervisor, storage and ingress adapters. A versioned plan contains the
service ID, upgrade ID, both master endpoints and epochs, release and
configuration fingerprints, inventory, per-route capacity limits, ingress
revision, and the intended end state. Store it independently of either
master. Protect operations with an authenticated management path.

Use conditional writes in a durable, strongly consistent store. The key
for ownership is a stable host and device set, including any shared
transport or storage resources. Expand each move to the transitive
[workload dependency set](../architecture/node-management.md#distributed-execution-groups).
Reserve all members together. A strict one-host plan rejects a multi-host
set and reports the affected hosts. Use a separate explicit group plan
when the workload spans hosts.

Each record carries the upgrade ID, step ID, controller term, owner,
generation, phase, old and new identities, exact release paths and
evidence of retirement. A supervisor persists the highest accepted
generation and desired assignment across process restarts, checks the
current grant before starting a child and refuses stale commands. Losing
a controller lease stops changes. It never proves an old writer is gone.
No store access belongs on the token path.

| Phase | Required evidence and action |
| --- | --- |
| Owned by A | Verify the source epoch, incarnation, assignment and role generations. Reserve the step and prevent automatic restart, reassignment, new loans and conflicting operations for the set. Keep unrelated work running. |
| Draining A | Preview the same drain plan that will execute. Close new work, finish accepted requests and check queued and reserved work, preprocessing, media, generation, transfer dependencies and the local barrier. Keep A's control session alive. |
| Released by A | Verify the matching stop receipt, withdrawal of routes and exports, local child exit, and settled remote I/O. Persist the evidence. Neither side can now launch under the old grant. |
| Assigned to B | Commit the new generation and destination by compare-and-swap. Deliver the grant to the supervisor. Only B may start the new workload, initially excluded from public traffic. |
| Serving on B | Verify fresh registration, assignment, actual replica roles, healthy heartbeats, storage inventory, linked model routes and end-to-end probes. Update traffic by conditional write. Reconcile before the next step. |

Write intent before each side effect and record observed results afterward.
Retries use the same operation key and target identity. On controller
restart reread both masters, supervisor state and ingress revision. If an
epoch changed, stop progression and reconcile. Numeric operation IDs can
recur. A lost reply requires reading the current state, never blindly
starting another child. During the initial upgrade an old binary may not
understand grants. Require exclusive control of its launcher and enrollment
before admitting that host to this plan. Block the move if another launch
path can restart the old assignment.

## Traffic and progress

1. **Prepare B.** Start only its master process. Give it separate listeners,
   process identity, gateway ID range covering all HTTP workers, logs and
   mutable files. Check CPU affinity against colocated workers and helpers.
   Keep its public weight zero. Render B's configuration from validated
   operator intent, including actual runtime overrides. Verify a readback.
   Freeze changes or apply and verify a versioned update to both sides.
2. **Seed routes.** Prefer spare workers. Otherwise move one eligible
   placement at a time until B can preprocess, prefill, decode and deliver
   at least one tier. Include vision and auxiliary capabilities where
   required. A must carry the entire offered load for each route until
   its counterpart is verified. Check the projected capacity after removing
   the next placement, before adding it to B. Refuse a plan without a
   feasible intermediate state.
3. **Verify a placement.** Use the existing
   [drain preview and operation](../reference/admin-api.md#drain-settings)
   with finish and a non-forcing deadline. Start with a reversible full
   pause where supported. For binary replacement, continue to workload
   stop and retire the old application agent through the supervisor.
   A workload restart alone runs the same agent binary. Respect
   [physical retirement](../architecture/fault-tolerance.md#tracking-physical-retirement)
   on every participant. A missing node, elapsed timeout, local idle
   counter or late stop receipt alone cannot authorize reuse.
4. **Ramp by route.** Route each HTTP request once, including requests on
   reused connections. Preserve SSE, cancellation, request correlation and
   end-to-end deadlines. Never replay a request with uncertain acceptance.
   Use synthetic requests and a small canary before increasing B's share.
   Test each required model and tier, a remote P/D transfer where needed,
   streaming, cancellation and representative cache misses. The
   [readiness probe](../../crates/keel-gateway/src/readiness.rs) can check
   just one tier. Count only measured, usable capacity.
5. **Retire A.** Before taking away A's last producer, decoder or auxiliary
   route, set that route's A weight to zero and verify ingress propagation.
   Drain all admitted work, including unsubmitted gateway requests,
   retries and streams. Stop background placement and wait for outstanding
   grants and transfers. Switch the default administration target, hooks,
   monitors and future launch manifests to B with explicit epoch checks.
   Only then retire A's master process independently of its colocated
   worker. Preserve the allocation and shared helpers.

For each tier, choose a traffic fraction for B such that both sides fit
their measured decode demand, concurrent slots, memory and queue limits.
Sum predicted uncached prefill tokens per second over **all** tiers on
each side. Include cold cache, image work and in-flight demand draining
at the previous weights. Enforce the operator's safety margin and minimum
replica counts independently. Pause on rising queue age, TTFT, stream
gaps, failed transfers or errors beyond configured thresholds. A ramp
back to A is allowed only within its remaining capacity.

## State and recovery

| State | Rule |
| --- | --- |
| Queues, grants, KV directory, tickets, staged inputs, active output | Finish under the original master. Never import runtime handles into B. Evacuation within A protects only A. Explicitly approve any cold-cache or discard policy. |
| Model and tier configuration | Preserve effective settings, base placements, locks and disabled tiers. Resolve or unwind loans before moving their owners. Rebuild B's ledger from intent and fresh identities. |
| Logical cache credit and accounting | Separate per-request usage from physical hits. If cross-release credit is required, use one authoritative history service or a verified snapshot plus ordered, deduplicated updates. Block overlapping traffic when the required guarantees are unavailable. Never let both processes write one snapshot. |
| Request IDs, operations and telemetry | Keep gateway ranges disjoint. Qualify records by release, master epoch and request or operation ID. Route cancellation to the accepting gateway. Maintain exactly one owner of external side effects per event. |

Before release, abort a reversible drain and verify admission at A.
After release, a rollback is another grant with a higher generation and a
fresh registration. If B might have started, fence B first. A rollback
may require model reload and cache warming. If the source dies before
proving retirement, quarantine the affected resources. If B fails after
acceptance, some streams may fail. Never promise recovery of their sockets.

## Optional warm handoff

For a compatible pair of releases, extend managed sessions with a
negotiated handoff capability. Keep the existing worker executable,
weights and engine session alive only if the engine, runtime policy,
workspace layout, transfer provider and model all explicitly support it.
This can move the master without reloading the model. Replacing that
worker's executable still requires a separate rolling step.

1. B reserves a compatible placement in shadow mode. Its session can
   validate inventory but cannot issue execution or transfer commands.
2. A fully pauses the set, settles all readers and writers and withdraws
   its grants. The node invalidates old imports and exports, confirms
   provider-level revocation and records a durable detached state. Extend
   the agent to recognize this planned transition separately from
   unexpected router loss. Keep ordinary disconnect fencing intact.
3. Commit ownership to B. Bind a fresh control session and incarnation,
   reset local queues and cached peer descriptors, re-register regions
   with fresh transport keys and install B's mappings before admitting
   work. Reject old commands, receipts and delayed peer traffic. Start
   with empty logical KV ownership unless a separate verified inventory
   protocol proves each retained slot.
4. If revocation, rekeying or remapping is unsupported, use the drained
   replacement path. Never bypass a failed fence. Revoking ownership is
   the point after which a simple resume on A is no longer safe.

## Implementation and acceptance

First implement a read-only planner and a resumable controller with
preview, start, status, pause, resume and reverse operations. Integrate
independent master and worker supervision, then ingress and release
adapters. Keep the optional warm protocol behind capability negotiation
in the router, node and transport crates. No model-specific logic belongs
in the ownership protocol.

Before production, run two independently built masters against mock
workers. Hold a stream open on A while B takes new requests. Exercise a
missing tier, canceled request, stalled transfer, failed worker launch,
controller crash at each phase, stale supervisor restart, lost receipt,
epoch change and reverse move. Assert no duplicate admission, no overlapping
device or region ownership, no lost terminal accounting and no progress
without fence evidence. Repeat with real GPUs and RDMA, including an
outstanding remote reader and a delayed message from the old session.
Measure the worst intermediate capacity, tail TTFT and stream gaps for
both releases before setting rollout thresholds.

### Proposed controller API

These operations belong to a stable management endpoint outside A and B.
They are not existing Keel admin routes.

| Request | Contract |
| --- | --- |
| `POST /v1/upgrades/preview` | Read-only. Resolve both releases, placement closure, admission routes, blockers, projected capacity during every step and a plan fingerprint. No reservation. |
| `POST /v1/upgrades` | Supply the fingerprint, idempotency key, expected source epoch, inventory and ingress revisions. Reject changed inputs. Acquire exclusive rollout authority and return an operation ID. |
| `GET /v1/upgrades/{id}` | Return the current phase, both epochs, per-host generation and owner, observed barriers, traffic weights, capacity margins, last error and safe next actions. |
| `POST /v1/upgrades/{id}/pause` | Stop issuing new changes. Continue tracking submitted work, preserving ownership and waiting for known barriers. |
| `POST /v1/upgrades/{id}/resume` | Reconcile hosts and ingress, recompute safety checks and advance one step at a time. |
| `POST /v1/upgrades/{id}/reverse` | Produce and validate a reverse plan from actual ownership. Preserve active streams on both sides. |

All mutations require an expected controller revision and an idempotency
key. The same key and body return the original operation. A mismatched
body or stale revision is a conflict. Never accept a bare node ID without
its owning master and current instance. Expose projections for the next
move alongside current counts so the operator can see what blocks it.
