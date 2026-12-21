# Elastic Prefill and Decode with live request transfer

**Status** — Implemented for exact-resume Step replicas:
[symmetric profile activation](#symmetric-profile-activation)
(`std.profile_activation`),
[live request transfer](../components/qos.md#live-request-transfer) and host
parking (`router.elastic.command`/`.receipt` v2, `router.elastic.writer` v1,
`OutputCheckpoint`, and the `std.slot_*` / `std.cut_receipt*` /
`std.resume_manifest*` IPC extensions),
[segmented fixed-page KV extents](#elastic-kv-storage)
(`std.kv_extent_map`/`unmap`),
[elastic loan configuration](../reference/configuration.md#elastic-prefill-and-decode-loans)
and grouped planner (`observe`/`enforce`), and the
[elastic loan Admin API](../reference/admin-api.md#elastic-loan-operations).
Remaining future work — explicitly marked below — covers the generalized
`ResidencyProvider` resource abstraction, `custom::{profile,residency,continuation}`
helpers, concurrent old-and-new profile coexistence without quiescence,
non-fixed extent types, predictive donor cost modeling, and the full 14-stage
per-loan causal timeline and extended telemetry counters.

**Repository paths** — The standalone Python SDK lives under
`python/keel_engine/`. The vLLM engine overlay source lives under
`engines/vllm/keel/` with tests under `engines/vllm/tests/`; applying the
overlay with `engines/vllm/apply.sh` exposes those directories as `vllm/keel/`
and `tests/keel/` inside an upstream vLLM checkout. Check the deployed runtime
and hardware profile before drawing conclusions from illustrative examples below.

## Decision

Change what a replica accepts independently of where its previous requests
finish. A compatible live replica can stop taking work for its old role,
pause each incumbent at a committed boundary, put that work back in its
original tier and start accepting the new role in the same process. A
request may wait mid-stream. Its HTTP connection, accepted output, retry
budget, bill and queue age survive. The destination may be on a different
node. Support both a partial prompt and a generation with visible output.

Separate three decisions with different completion times.

1. **Scheduling.** The Router chooses a loan, closes old admission and owns
   every request transfer. The original replica remains the return destination.
2. **Execution.** A live process advertises a set of prepared profiles. A
   profile may open a limited route, such as text Prefill, before optional
   capabilities are resident. The first usable scheduling turn and full
   capacity have distinct acknowledgments.
3. **Residency.** A node asynchronously changes which resources occupy device
   memory. A role switch never implies permission to overwrite memory.
   Background work can continue after admission changes.

The required path transfers incumbents. Local completion of an already
submitted final step is useful. Waiting for an entire long response as the
usual transition strategy fails this design. Keep the existing drained
operation as an explicit compatibility mode. An automatic live loan must
never silently restart an engine or a workload.

**Latency objective.** Stop issuing new source steps by the next owner turn
after accepting a freeze. Bound the wait for computation by already issued
work, including a depth-two chain and any required commit operation. A large
state transfer, a busy destination, a full output pipe or a cold resource
can still take time. Report those costs separately. No promise of zero
inter-token interruption or of constant-time transfer of a long context.

### Reading order

- [Current behavior and ownership](#current-behavior-and-ownership)
- [Contracts and component boundaries](#contracts-and-component-boundaries)
- [Pause, queue and resume](#pause-queue-and-resume)
- [Continuous output across nodes](#continuous-output-across-nodes)
- [Device and host residency](#device-and-host-residency)
- [Adapter and engine implementation](#adapter-and-engine-implementation)
- [Loan policy](#loan-policy)
- [Worked placement trace](#worked-placement-trace)
- [Operations and failure handling](#operations-and-failure-handling)
- [Implementation and verification](#implementation-and-verification)

## Current behavior and ownership

Read [framework boundaries](../development/framework-boundaries.md),
[engine contract](../architecture/engine-contract.md#state-at-a-cut),
[control](../protocols/control-plane.md), [streaming](../concepts/streaming.md)
and [QoS](../components/qos.md) first. The following are important constraints
on the implementation.

| Component path | Architectural role | Design constraint |
|---|---|---|
| [Router roles](../../crates/keel-router/src/router/roles.rs), [cluster](../../crates/keel-router/src/cluster.rs) | `pending_role` closes placement. A dense per-replica index tracks charged leases. A shared sweep checks retirement, readers and non-offloaded queued handoffs for the remaining donors. Only a same-engine D tier move bypasses that drain. ACK publishes role and generation. | Preserve the D tier shortcut. Live evacuation runs on a separate movement state machine; removing the busy check would leave real owners behind. |
| [NodeMaster](../../crates/keel-node/src/master.rs), [recovery](../../crates/keel-engine/src/replica/recovery.rs) | `on_set_replica_role` checks quiescence. Hot change sets role, tier and generation. Restart builds a replacement. Lead triggers are polled according to the current P role. | Drive old receipts, cancellation and lead work by lease while transitions overlap. Check both ends of every change. |
| [Router request](../../crates/keel-router/src/router/request.rs), [resource owners](../../crates/keel-router/src/router/resources.rs) | Prefill can own a D allocation before it finishes. `Generation` can still own a pull source. `pending_job` is optional. | Retain a portable job reference at initial admission. Never assume the Router still owns the complete job at D freeze. |
| [Engine runtime](../../crates/keel-engine/src/runtime.rs), [replica](../../crates/keel-engine/src/replica/mod.rs), [journal](../../crates/keel-engine/src/journal.rs) | `ActiveSeq` tracks speculative upper bounds, committed rows, in-flight tickets, staged operations, private snapshots, seals, output history and retry state. | A scheduler position, a reusable page or a last sampled ID alone cannot represent a cut. |
| [Continuation](../../crates/keel-engine-protocol/src/generation.rs), [IPC](../../crates/keel-engine-protocol/src/protocol.rs) | `Continuation`, `RetainedHistory`, `SlotOp::Save/Restore`, exact continuation capability and handoff records define cursor semantics. | Reuse these cursor rules alongside the movement ownership, output, credit and capability contracts. The unrelated router `admission::domains::Continuation` is a routing decision. |
| [Stream slot](../../crates/keel-stream/src/slot.rs), [encoder](../../crates/keel-response/src/encoder.rs), [node bridge](../../crates/keel-node/src/stream_bridge.rs), [gateway ingress](../../crates/keel-gateway/src/ingress.rs) | D parses and encodes. The gateway consumes its pending request on the first `RESPONSE_STREAM` open and indexes the result by Link stream unless writer handover is active. | A second ordinary open cannot continue a response. Movable responses require both portable output state (`OutputCheckpoint`) and explicit writer handover (`SEAL_WRITER` / `ATTACH_WRITER`). |
| [QoS planner](../../crates/keel-qos/src/qos/planner.rs), [live projection](../../crates/keel-qos/src/qos/live.rs) | Maintains base placements, limits, tier borrowing, separate clocks, the baseline P/D cost heuristic, and the opt-in elastic loan planner (`planner/elastic.rs`). | Keep one owner loop per pool so baseline and elastic P/D decisions never conflict. |
| [Memory](../../crates/keel-engine/src/memory.rs), [KV backing](../../crates/keel-engine/src/kv_pool.rs), [VMM](../../crates/keel-cuda/src/memory.rs) | Rank budgets, shareable allocations and fixed region geometry support base plus segmented extension bindings. | Resizing requires accounting and mapping generations across the directory, Fabric, node and rank processes. |

### Deferred evacuation

The router starts evacuation when it closes admission for an in-place P/D
role change, including a manual change. Each owner advances independently.
A compatible session must advertise exact resume and the node must support
the negotiated [movement messages](../components/qos.md#live-request-transfer).
The router checks the complete rank inventory and fixed page layout, eligible
target role and tier, transfer reachability, available workspace and home
generation. Interleaved rank groups and variable-page layouts require
a different transfer planner and stay on the fallback path. A resumed
prompt reserves private handoff slots for the final producer save.
Generation imports restore their checkpoint directly and leave these
slots available for incoming handoffs. A pending
import, output fence, early binding, shared load or checkpoint write can
delay its own request while other members move. A late reservation receipt
cannot freeze a request whose pause window is already closed. The router
returns the reservation and the original execution continues.

The planner excludes preparations without retained inputs before choosing
a donor, so they cannot consume a rebalance opportunity. A queued vision
preparation has no text lease yet. For a hot P-to-D change,
the router verifies that each such request still has a media reference and
an interchangeable producer that can admit its image rows and prompt.
It closes the donor to admission, cancels the previous preparation and
requeues vision work using the retained media handles. The replacement
gets a fresh attempt identifier. Late successes and failures cannot affect
the new attempt. Without these prerequisites the role proposal is rejected.
An admitted prompt keeps its checkpoint and unconsumed embeddings instead.

A draining producer with a compatible Prefill peer and sufficient lease
capacity suppresses new early Decode bindings, even when all movement
credits are busy. An independent scan of at most 256 lease positions and
eight release candidates per slice revisits outstanding bindings as
routes recover. A Hybrid peer or one that fits the prompt but cannot hold
the actual lease does not qualify.

A draining decoder checks its own early bindings in slices of up to 256
live leases and eight release candidates. A partial slice continues after
1 ms. If no compatible decoder is available yet, the router keeps the
original grant and retries after 50 ms. Returning an unused reservation
does not require a checkpoint. Even after cancellation, a matching
producer release receipt plus decoder retirement frees the decoder while
the producer retains its own lease until it finishes.

If a target starts draining during inactive import, the router aborts that
import and waits for the target's receipt before retrying. Cancellation
during this interval keeps the same reader fence. The original pause
deadline still applies. The destination's role generation stays fixed
through activation, including during a Decode tier change. The node reports
activation after the first advancing step. The pause watchdog remains armed
until that receipt or a terminal lease receipt. A subsequent role change
requires no additional progress threshold beyond this activation fence.
A fresh prefill replay begins its own physical cursor.

A network node with an exact-resume replica warms one unpublished 256 MiB
host mapping on its worker pool. Each source can take the spare once when
the full mapping fits its available byte budget. Other reservations request
the precise grant asynchronously. The node charges the actual allocation
before dispatch, then rechecks the lease and role before replying. Cancellation
retains the charge until the worker finishes. Budget an additional 256 MiB
per eligible NodeMaster for the next standby mapping. A mapping previously
exported to a peer never returns to the standby slot. The encoder writes
directly into the registered mapping before publishing its digest.

Each slice visits at most 256 indexed positions and considers at most eight
requests, bounded further by available request and byte credits. A rotating
cursor resumes after the previous slice. Each selected lease reserves space
for metadata first. A prompt may use a grant below the metadata
ceiling. Generation needs more than 32 MiB to include the maximum output
envelope. The source checks the actual encoded size against its grant before
sealing. Spare credit can cover the KV bytes of all page ranks
for a parked fallback. When the full KV footprint exceeds that budget, an
open destination can still import directly. The source retains its old
lease until a matching target receipt arrives. A rejected direct-only
import can try another compatible destination under the original pause
deadline. The initial admission deadline orders resumes. Its expiry while
a request runs does not veto a later cut. Gateway cancellation and the
movement pause watchdog continue to apply.

An advancing partial scan resumes after 1 ms. A completed sweep without
progress backs off from 50 ms to one second. Completed transfers, load
receipts and retirement of a recalled binding wake the operation. Receipts
coalesce into a single planning slice for the affected replica. A rejection or thaw before publication
returns only its own credit. Live owners can try again. Retry timers belong
to the operation and cannot survive a change of epoch or incarnation.
The final role command still waits for all owners and retirement fences.
A restart or lack of compatible support leaves the donor draining safely.
The counters `elastic_no_exact_resume_total`, `elastic_unsupported_layout_total`,
`elastic_budget_wait_total`, `elastic_route_wait_total` and
`elastic_reservation_rejected_total` distinguish preflight and source delays.

### Why separate these operations

Role switching cost depends on drain, transfer and Decode preparation.
Treat illustrative figures in this document as examples only; no
implementation here establishes exact mid-generation migration.

## Contracts and component boundaries

### Ownership and dependencies

| Layer | Owns | Must leave to another layer |
|---|---|---|
| `keel-engine-protocol` and `keel-scheduling` | Portable cut and profile descriptors, compatibility predicates, stable extension identities, negotiated limits and costs | Model record layout, CUDA bucket lists and launch recipes |
| `keel-router` | Logical job, authority, wait indexes, credits, page references, routes, movement transactions, base placement and loan journal | Choosing policy thresholds, inspecting private tensor state |
| `keel-qos` and `keel-sim` | Deterministic policy using immutable projected facts and elapsed time | Direct network, device, model or file operations |
| `keel-node`, `keel-engine` | Execution gates, per-sequence progress, transfer grants, resource transactions, rank receipts and retirement | Vendor kernels and checkpoint interpretation |
| `keel-pages`, `keel-transport`, `keel-cuda` | Extent accounting, allocation, host/device mapping, ordering, transfer and deregistration fences | P/D preferences or adapter semantics |
| `keel-render`, `keel-tokenize`, `keel-stream`, `keel-response`, gateway | Portable output snapshots, transport sequencing, HTTP ownership, flow control and cancellation | How a backend computes logits |
| `keel-serving` | Validated configuration, embedding, live change publication, status and admin | Direct dependencies on `keel-models` or a particular Python engine |
| `keel-models::custom` | Optional reusable model authoring helpers, recipe composition, vLLM launch and codec glue | A required dependency for external implementations |
| `keel-models::deepseek_v41` and `engines/vllm/keel/models/deepseek_v41/` | Concrete profiles, precision, component dependencies, tensor contents and model-specific eligibility | Router ownership, global queue fairness or socket handling |

The framework must work with a second, CPU-only model with no CUDA, no
image input, no draft and either state-only or ordinary paged storage.
Keep `custom` a client of public contracts. Model-neutral types live below
`keel-models`. Do not duplicate the control plane there.

### Capabilities and identity

Keep [Offer → Plan → Ready](../protocols/capability-negotiation.md) immutable
for the lifetime of the session. Negotiate a **profile envelope** at startup.
It describes all allowed profiles, directions and transition pairs, including
the maximum dimensions the process can prepare. A separate, versioned
**resident profile** describes the currently usable subset. The protocol crate
defines these types in [`keel-engine-protocol/src/elastic.rs`](../../crates/keel-engine-protocol/src/elastic.rs):

```rust
pub struct ProfileSpec {
    pub version: u16,
    pub id: String,
    pub roles: Vec<ExecutionRole>,
    pub limits: ExecutionLimits,
    pub capabilities: CapabilitySet,
    pub resources: Vec<(String, u64)>,
    pub transitions: Vec<String>,
    pub continuation: Option<ContinuationSupport>,
}
pub struct ResidentProfile {
    pub version: u16,
    pub replica: Digest,
    pub profile: String,
    pub profile_generation: u64,
    pub mapping_generation: u64,
    pub limits: ExecutionLimits,
    pub ready: CapabilitySet,
    pub receipt: Digest,
}
pub struct ContinuationSupport {
    pub version: u16,
    pub export: PhaseSet,
    pub import: PhaseSet,
    pub codecs: Vec<StateCodec>,
    pub max_checkpoint_bytes: u64,
    pub history: Vec<String>,
    pub output: Vec<String>,
}
```

In the current registration path, `Replica` publishes its profile envelope in
`caps.extensions["profile_activation"]` (`rows`, `members`, `vision`, `prefill`,
`decode`, `require_decode_graph`) and switches resident profiles via the
`std.profile_activation` extension (`ProfileControl::{profile, reconfigure_profile}`;
see [ELASTIC.md](../../crates/keel-engine-protocol/ELASTIC.md#resident-profiles)).
`ProfileSpec` is exported by `keel-engine-protocol` and validated by
`ResidentProfile::within`.

- `ResidentProfile.replica` hashes the replica incarnation and engine session
  identity (Master epoch, node ID and incarnation, assignment generation,
  replica ID, replica epoch and engine session identity). Use a separate
  monotonic `role_generation` for admission changes. A profile change
  increments profile generation even if the role stays the same. Bind a
  transfer to the exact source and destination identities and mapping generations.
- `ExecutionLimits` includes rows, members, context, modes, ticket depth,
  auxiliary capacity, supported shapes and effective batch policy. Ready
  requires the intersection of the selected plan, current physical resources,
  installed components, runtime limits and all required ranks. A ready
  receipt cannot increase the envelope. Use the same projection for local
  admission, Router placement, direct hybrid work, resume, failover and recovery.
- Advertise P-cut export/import and D-cut export/import independently, per
  policy family, media mode, storage domain and topology. Check directed
  transfer routes, exact numerical and sampler contracts, tokenizer, adapter,
  mandatory components, parser/encoder version, rank shard translation and
  output transport support. Prefix compatibility alone cannot authorize
  any of them. Precompute compatible edges at registration and profile changes.
- [`ReplicaRuntime`](../../crates/keel-engine/src/runtime.rs) exposes optional
  cut-control methods (`begin_freeze`, `poll_frozen`, `export_cut`, `thaw`,
  `import_inactive`, `activate_imported`, `abort_import`), defaulting to
  `RejectReason::Unsupported`. They compose with `ReplicaComponent`,
  `StateProvider`, `Movability` (`Stateless`, `Rebuildable`, `Portable`,
  `Immovable`), and [RoleBinding](../../crates/keel-engine/src/component.rs)
  for role-scoped lifetimes. Session components survive a switch, and unknown
  stateful participants block transfer. Generic profile planning and
  `ResidencyProvider` ports on `ReplicaRuntime` remain planned future work.
- A Step backend must implement per-member cuts. A Request backend may
  opt in through a native exact suspend/export/resume contract with a
  certified no-more-output fence. Private or leased engines without that
  contract retain their current behavior. A handoff connector, `Mixed`
  support or ordinary request cancellation alone cannot qualify. Treat a
  multi-node execution group as one placement only after implementing a
  group-wide barrier. Decline partial member moves in the interim.

### Identity and generation rules

| Identity | Changes when |
|---|---|
| `ReqId`, original tier, ingress, namespace, billing transaction | Remain stable for the entire request |
| Engine `AttemptId` and output retry epoch | Follow existing regeneration semantics. Moving retained output consumes no retry. Map fresh physical session IDs to the same logical attempt. |
| `owner_epoch` | Router authorizes a different executor or fences the old one for parking |
| `MoveKey` (movement) and `TransferId` (engine/transport) | `MoveKey` (`req`, `sequence`, `owner_epoch`, `lease`, `replica`, `replica_epoch`, `generation`, `node`, `incarnation` in [`wire/elastic.rs`](../../crates/keel-router/src/wire/elastic.rs)) identifies one logical movement attempt; `TransferId` independently identifies each engine/transport copy operation |
| `LeaseId` and `SlotRef` generation | A new physical allocation is made. Never copy source slot IDs into a target table. |
| `frame_seq` | One encoded response frame, including control frames. Preserve the existing `EncodedChunk.seq` sequence across moves. |
| `LoanSpec.operation_id` | One temporary placement from an immutable captured base to a borrower and back, tracked in the router loan journal |

Use owner identity plus the relevant physical generation on callbacks.
A stale message may retire its own outstanding physical work. It cannot
change placement, publish a token, charge a new attempt or free a newer grant.

## Pause, queue and resume

### A continuation is scheduled work

[Router queues](../../crates/keel-router/src/queue.rs) provide a shared
admission envelope (`Work`) alongside `Continuations` and `WaitIndex`, while
keeping the P and D indexes optimized for their different costs. One logical
job occupies one runnable index. A phase change moves the index entry.

```rust
pub enum Work {
    Fresh(ReqId),
    Handoff(ReqId),
    Resume(ResumeRef),
}
pub struct ResumeRef {
    pub unbounded: bool,
    pub deadline: Instant,
    pub arrival: Instant,
    pub req: ReqId,
    pub owner_epoch: u64,
    pub move_id: u64,
}
```

Use compact indexes or boxed cold variants. Never place history vectors,
compiled objects or activation tensors in the queue element. Extend the
existing request table with one migration owner holding the incumbent
state, checkpoint grant and any tentative target. Queue references do not
own independently droppable copies of the job. A completed prompt waiting
on D retains ordinary handoff semantics unless that handoff itself must move.

- P resume goes through `drive_prefill`, its original model/domain service
  ledger, group share, active quotas, physical fits, context partition,
  incremental page charging and Vision eligibility. Price remaining work at
  the validated execution cursor. Do not look up a cheaper generic prefix
  and discard the saved state.
- D resume goes through `drive_decode` with a target-specific import demand.
  Include committed length, private state sizes, remaining tokens, profile,
  reserved target pages, output route and transfer ETA. A resume after
  sampling starts in generation. Never run a synthetic prompt or re-emit
  the first sample. Ordinary handoffs keep their own receipt validation.
- Keep existing cross-tier service ordering. **Within a selected tier and
  eligible phase, ready continuations precede never-dispatched work**,
  including a fresh handoff competing for a D seat. Order continuations
  by inherited absolute deadline, oldest original arrival and ReqId.
  Reserve room in the bounded D candidate window before ordinary lookahead.
  A blocked head can be bypassed for a fit. Retain its order and wake it
  when the blocker changes. When both P and D compete on one device,
  choose compatible ready continuations first subject to current latency
  reservations and the tier budget.
- Preserve priority into `BatchPolicy`. After import, an unserved resumed
  sequence receives priority for its **first accepted advancing step**.
  A failed submission, ops-only restore or tentative grant cannot consume
  that priority. Then it competes as an ordinary active sequence and can
  share the same physical batch. Keep the existing running Decode latency
  reservation, speculative pairs and cost packing. Continuing a request
  cannot give its tier additional share or indefinite priority on every token.
- Maintain `WaitIndex`, prior accumulated wait, original absolute deadlines,
  cancellation lookup, count, bytes and pinned-page quotas. Run expiry in
  both indexes and during transfer. Keep a separate pause deadline from
  freeze acceptance through the first advancing step. End-to-end deadlines
  continue to run. Do not allow an internal retry to reset either clock.
  Limit concurrent movement and suppress repeated movement of the same
  request until progress. This bounds fresh-work starvation without
  promoting unrelated fresh jobs ahead of eligible resumes.

Retain the immutable token source, policy, original request metadata, input
artifact references and output specification for a movable request. Reuse
existing job/cache references and existing accepted-token storage. Transfer
a bounded missing slice or a sealed buffer with lifetime accounting. Avoid
another full copy of a million-token prompt or an extra history append on
the common path. If the runtime cannot retain or reconstruct required data,
mark the job immovable before promising a live loan.

### Freeze at a committed boundary

The Router takes a snapshot of affected lease owners from an indexed
replica-to-request map. Include active, prepared, pending Link commands,
offloading, cancelling and retiring ownership. Close *new* grants to the old
role and increment a transition fence. A queued command accepted before the
fence is either positively rejected as unapplied or included in the freeze.
Resolve Link ordering per session. Inspect already submitted and outbox
commands as well as currently active sequences. Count every affected job once.

1. On the engine owner loop mark each selected sequence freezing before
   building another plan. Remove it from eligibility, including lookahead.
   Unsubmitted staged work uses normal rollback and `on_not_submitted`.
   Finish submitted tickets in dependency order. Keep unrelated members of
   a shared ticket running. Never cancel an entire batch to move one member.
2. For two issued prompt chunks, wait for both accepted completions. Fold
   accepted rows, write receipts and physical mappings before reading the
   cursor. For a submitted Verify, settle its accepted prefix, scores,
   rejected suffix and RNG. For Draft without Verify, use one bounded
   paired Verify or a backend-certified discard that restores proposal
   state and draws. Forbid another draft or a new lookahead chain.
3. Settle stream feedback, parser retry, grammar and mask jobs, component
   callbacks and device writes for the selected slot. Require zero outstanding
   producers of its snapshot bytes, no provisional token and no unaccounted
   writes. Reconcile `upper` to the confirmed cursor. A terminal result wins
   and exits through normal completion. A retry that wins advances the
   parser epoch first and invalidates previous export work.
4. Seal a cut at the earliest supported point. A backend can require bounded
   alignment or a final state-save ticket. Include a partial tail explicitly.
   Replay from an earlier legal checkpoint only with a declared, bounded,
   deterministic catch-up plan that cannot sample, publish, bill or mutate
   protected pages twice. No full prompt replay as a hidden fallback.
5. Acknowledge frozen only after local state, output publication and every
   participant agree on one cut. Continue polling the reactor, TP completions
   and other requests. Represent a freeze as state on the participant, never
   a blocking wait inside the scheduler.

| State at barrier | Required action |
|---|---|
| Fresh queued or never delivered | Retarget the existing entry, reclaim only proven-unpublished grants. No GPU snapshot. |
| Loading, waiting on Vision or shared gather | Detach only this waiter. Retain dependencies, cancel or finish private DMA with a fence. Redirect immutable input references. Preserve the correct covered spans or re-encode remaining inputs on an eligible target. |
| Partial P without D binding | Freeze at the confirmed prompt cursor and move required pages, partial planes and private state. Recompute the remaining forecast on restore. |
| P with prepared D, pre-transfer waves or early binding | Stop issuing new waves. Before commit, cancel the D preparation with positive no-activation evidence and fence all writes, or finish the existing handoff. Do not roll back a commit in flight. Route pending seals, frontier and lead notices by the original lease until resolved. |
| Final P sample, push commit or queued pull | If sampled, preserve the single pending token. Finish or park the existing handoff including its source grant. Resolve paired producer and activation receipts before choosing a D owner. Offloaded handoffs do not retain a GPU just because their request remains queued. |
| Prepared D being taken away | Redirect the upstream reservation through the same binding cancellation or commit rule, even when P is a different node. Never treat an unactivated seat as a running decoder. |
| Active D or hybrid past its first sample | Freeze the generation and output together. A hybrid before first sample uses the P cut. Retire local continuation charges exactly once. |
| Cancellation, final output, pending physical release | Settle or fence existing work. No additional resumable request is created. |

### Portable state

Use [the generation cut](../architecture/engine-contract.md#state-at-a-cut).
Write `P` for original prompt length, `g` for retained generated count, `C`
for the next KV write and `R` for the protected end. All intervals are
half-open. P before sampling has `g=0`, `C<=P` and no pending sample. During
replay `C` may precede `R`. Generation has `g>0`, `C=P+g-1` and exactly one
pending next input, the last retained sample. For a prompt of 1000 and seven
accepted tokens, restore at 1006 with token seven pending. Do not consume it
during history reconstruction or emit it twice. Preserve the original budget.

[`CheckpointManifest`](../../crates/keel-engine-protocol/src/elastic.rs)
defines the versioned portable manifest alongside `MovePayload` (in
[`wire/elastic.rs`](../../crates/keel-router/src/wire/elastic.rs)) for the
node transfer payload:

| Section | Serialized fields and ownership |
|---|---|
| `Logical` | `job`, `tier`, `ingress`, `deadline_ns`, `billing`, `service`, `policy_digest` (original prompt, sampling params, media spans, tenant and model name travel in `MovePayload`) |
| `Execution` | `receipt` (`CutReceipt` with `attempt`, `owner_epoch`, `cut`, `rng_algo`, `rng_state`, `lookback_includes_pending`), `model`, `prompt_digest`, `retained`, `original_budget`, `seed`, `codec` |
| `Memory` | `page_tokens`, `kinds`, `pages_per_kind`, `tail_tokens`, `ranks` (physical page descriptors and transport grants travel separately in `FreezeMoveDone` / `DirectPages` and `ImportMoveReq`) |
| `Components` | Ordered `Vec<ComponentState>` carrying `codec`, `rebuild`, `digest` and `bytes` |
| `Output` | `epoch`, `retained`, `committed`, `frame_seq`, `retries_left`, `sealed`, `requires_attach`, `checkpoint` (serialized `OutputCheckpoint`) |
| `Integrity` | `id` (manifest digest), `namespace`, `readers`, `expires_ns`, `section_bytes`, `state_bytes`, `total_bytes` |

Never serialize an in-process `BufferSlice`, FD, raw pointer, session-local
record number, graph object or source page index as usable destination state.
Rebind references through grants with new generations. Validate lengths,
ranges, integer overflow, versions, policy and required participants before
allocation or mutation. Bound total bytes before reading sections. Move data
over existing registered transport or shared mappings, with small control
descriptors on Link. Reuse legal prefix pages by content and identity. Keep
the last partial page private. Handle partitioned cache kinds, state-only
models, empty participant sets where legal and destination shard conversion.
A prefix hit covers no private sampler state.

### Transfer and ownership protocol

Use one Router owner for linearization. The Link movement protocol is
implemented in [`keel-router/src/wire/elastic.rs`](../../crates/keel-router/src/wire/elastic.rs)
(`router.elastic.command` v2, `router.elastic.receipt` v2,
`router.elastic.writer` v1, and `router.elastic.check_writer_source` v1) and
handled by [`keel-router/src/router/movement.rs`](../../crates/keel-router/src/router/movement.rs),
[`keel-node/src/master/elastic.rs`](../../crates/keel-node/src/master/elastic.rs),
and [`keel-gateway/src/ingress/writer.rs`](../../crates/keel-gateway/src/ingress/writer.rs).
Every command and receipt carries a `MoveKey` binding the request, movement
sequence, owner epoch, lease, replica, replica epoch, role generation, node,
and incarnation, and transfer receipts also echo the manifest digest. A
repeated operation returns its recorded result; conflicting reuse is an error.

```text
Active(source,e)
  → Freezing → Frozen(source,e)
  → Parked(checkpoint,e+1) → Queued → Importing(target,inactive)
  → Ready(target,inactive) → Committed(target,e+2) → Active(target,e+2)
```

| `MoveCommand` / `MoveReceipt` | Owner transition and preconditions |
|---|---|
| `Reserve` / `Reserved` | Reserve queue and staging credits, compatible onward route, output fence capacity and bounded copy workers. Reject (`Rejected`) before freezing if unavailable. |
| `Freeze` / `Frozen` | Source retains execution ownership but stops issuing new steps. Freeze seals the output writer and stages immutable metadata/payload (and parked KV when direct import is unavailable) into a node-owned host region, returning `FreezeMoveDone` with the cut summary, manifest digest, sealed sequence, and Fabric descriptor. The source can still `Thaw` (`Thawed`) until parking commits. |
| `Park` | Compare-and-swap the Router owner at epoch e so the host checkpoint becomes the exclusive resume authority (`e+1`). Insert a `ResumeRef` entry using its reserved charge and retire the old executor asynchronously behind copy and writer fences. |
| `Import` / `Ready` | Admit through normal scheduling (`ImportMoveReq`). Acquire fresh lease, slot and mappings. Restore into an inactive slot on all ranks, validate generation and component/stream snapshots, and return `ImportMoveDone`. No sampling or publishing yet. |
| `WriterGrant` + `Activate` / `Activated` | Router atomically commits the unique job owner (`e+1` direct or `e+2` parked), sends `WriterGrant` (`router.elastic.writer` v1) to authorize the target writer at Gateway, and sends `Activate` to the target. Target opens `ATTACH_WRITER`, activates the imported slot, and reports `Activated` after the first advancing step. |
| `Retire` / `Retired` (or `Abort` / `Aborted`) | Release the host checkpoint after confirmation or a terminal fence (`Retire`), or abort an uncommitted inactive import (`Abort`) before retrying or thawing. `Failed` reports terminal movement errors. Wait for device events, IPC users, transfer receipts and transport fences before recycling any physical generation. |

A ready target may reserve a direct GPU-to-GPU import through the **same**
queue and scheduling rules. Skip the host copy of ranges already secured
at the target. Keep the frozen source until the inactive target and writer
are ready. Commit directly from e to e+1, then retire. On an uncommitted
direct failure thaw after fencing the target or finish the reserved park.
Use this path for hot targets. Source-independent parking remains mandatory
when the destination is busy. Deduplicate immutable prefix copies and
pre-copy read-only ranges during preparation. Copy the mutable tail only
after the cut.

For example, consider a D lending to P during a streaming response. The
following trace uses host parking because the destination D is initially
full. The source node can host the checkpoint after releasing its GPU slot.
It no longer owns the right to advance the sequence.

```mermaid
sequenceDiagram
    participant R as Router
    participant S as Source D
    participant H as Host store
    participant G as Gateway
    participant T as Target D
    R->>S: Close D admission and freeze owner e
    S->>S: Settle tickets, parser claim and feedback
    S->>G: Seal old writer through last sent frame
    G-->>S: Sealed through A
    S->>H: Store immutable cut and unsent output
    H-->>R: Stored with complete manifest
    S-->>R: Frozen with matching cut and writer fence
    R->>R: Commit parked owner e+1 and queue Resume
    R->>S: Retire old lease behind fences
    par Source can change role
        S-->>R: Ready for P with effective limits
        R->>R: Publish certified P capacity
    and Original tier schedules a free D seat
        R->>T: Reserve and import inactive slot
        H->>T: Transfer state and verified page references
        T-->>R: Import ready on every rank
        R->>R: Commit execution owner e+2
        R->>G: Authorize new writer from A+1
        G-->>R: Writer ready
        R->>T: Activate owner e+2
        T-->>R: Activated
        T->>G: Next frame A+1 on the existing response
        R->>H: Retire checkpoint after final reader
    end
```

The source branch requires retirement or safe coexistence for **all**
affected jobs. The coordinator records the readiness message and the
storage receipt in either order. Gateway acceptance of A belongs in the
manifest. An executor must never infer activation from receiving data.

**Bounded progress.** Reserve across all affected requests before closing
a donor. Estimate an upper bound including already issued writes. Guarantee
a compatible destination or reserved host storage for each cut
and at least one independent route to resume each phase. New admission
cannot consume evacuation credits. A full parking pool cannot wait for a
source lease that only its own successful export can release. Reject this
loan or select a different donor. A later fit failure releases tentative
charges, keeps the job eligible and backs off on the failed route. No
unbounded retry or busy loop.

Store the checkpoint in a separately budgeted, access-scoped host arena.
Use pageable backing with a bounded pinned transfer window unless a backend
requires direct pinned storage. Pin spanning live references until copies
complete. No eviction of the sole parked copy, no reliance on a disk cache
entry remaining present. A draining node must transfer custody or wait.
The initial implementation provides in-memory fail-stop semantics across
Master loss. It makes no crash-durability promise for a lost sole host copy.

## Continuous output across nodes

### What moves

Portable output handover is implemented through [`OutputCheckpoint`](../../crates/keel-response/src/handover.rs),
`OutputParser::export_portable` / `import_portable` ([`keel-render/src/output.rs`](../../crates/keel-render/src/output.rs)),
`StreamCheckpoint` ([`keel-stream/src/slot.rs`](../../crates/keel-stream/src/slot.rs)),
and `ResponseEncoder::export_portable` / `import_portable` ([`keel-response/src/encoder.rs`](../../crates/keel-response/src/encoder.rs));
see [Keel streaming](../concepts/streaming.md). The local clone path
(`OutputParser::snapshot`) remains for in-process parser retry, while movable
generations require compatible portable codecs on both source and destination.

| Owner | State required at suspension |
|---|---|
| [Detokenizer](../../crates/keel-tokenize/src/detokenize.rs), [render](../../crates/keel-render/src/output.rs) | Pending UTF-8 bytes, text assembly and token roles, partial stop matches, special/control delimiters, reasoning mode, tool-call index and IDs, partial name/arguments, validation state and diagnostic progress. Rebuild tokenizer tables and factories by digest. |
| [ParseState](../../crates/keel-stream/src/parse.rs), [StreamSlot](../../crates/keel-stream/src/slot.rs) | Both the published retry snapshot and speculative head, submitted usage, withheld atomic units, history, positions, visible-token accounting, pending token IDs and top scores, stop/finish state, parse policy, retry count, pending feedback and next flush delay |
| [ResponseEncoder](../../crates/keel-response/src/encoder.rs) | Target, surface, creation time, IDs, calls, frame counter, head/finished flags, per-surface open blocks and deltas, usage, buffered events, scores and finish markers |
| [EncodingChunkSink](../../crates/keel-node/src/stream_bridge.rs) and [ingress](../../crates/keel-gateway/src/ingress.rs) | Last emitted sequence, frames awaiting acceptance, last gateway-accepted sequence, terminal disposition and remaining quotas. The HTTP connection, writer, overflow queue, buffered body, delivery counters and timers stay at the gateway. |

Allow a codec to reconstruct deterministic parser state by replaying retained
IDs and scores in a private sink only if it reproduces the published boundary,
retry snapshot, accounting, IDs and uncommitted output exactly. Preserve batch
boundaries where they affect framing. Verify a canonical state digest. Use
an explicit codec for nondeterministic state. A destination cannot invent
a new response ID, tool ID or timestamp.

### Fence the writer

1. Negotiate the movable stream version at ingress. Give each logical response
   a stable request binding with an authorized executor generation. Keep an
   auxiliary index from physical `StreamId` to that binding. Preserve the
   fast path for non-moving responses. Teach streaming **and buffered**
   ingress to detach a producer independently of completing the HTTP body.
2. Stop new appends after the engine cut. Let the current parser claim finish,
   freeze its feedback mailbox and sequence the encoder and chunk queue on
   the owner loop. Resolve outstanding Retry before sealing the checkpoint.
   Assign each pending token, score and encoded frame exactly one owner.
   Capture unparsed input separately from parser history and encoded output.
3. Send `SEAL_WRITER` (or `SEAL_PENDING_WRITER`, which Gateway verifies with
   the Router via `CHECK_WRITER_SOURCE` before acknowledging a pre-head
   writer). Gateway closes acceptance for the old writer at a contiguous
   sequence `A` and returns `Result<WriterSealed, WriterError>` carrying
   `accepted_seq = A`. `A` covers frames durably owned by this live gateway,
   including queued frames, independently of socket progress. Preserve order
   behind previously accepted bytes. A fence cannot claim unreceived data.
   Keep replayable copies of frames `(A, last_encoded_seq]` in the snapshot.
   Ordered Link delivery sends the seal on the same normal-priority session as
   the transmitted prefix so Gateway acknowledges that prefix before detaching.
   Retain unsent frames locally. A broken Link before confirmation has
   ambiguous delivery and cannot authorize blind replay.
4. Router sends `WRITER_GRANT` (`router.elastic.writer` v1) to authorize the
   target session, and the target opens `ATTACH_WRITER` carrying logical
   binding, new owner generation, `A` and next sequence (acknowledged by
   `WRITER_ATTACHED`). It binds a replacement Link stream, bypassing the
   pending-request open path. An input that has never emitted a head retains
   exactly one pending head grant. Reconnect before a header, after a header
   with no visible bytes, after any chunk and during buffered accumulation.
   Existing response state survives all four cases.
5. After owner commit and gateway ACK, deliver exactly from A+1. Ignore
   duplicates at or below A. Fence stale writers and reject gaps or conflicting
   content. Preserve HTTP framing and flow control. An old link end after an
   acknowledged seal releases its transport only. A terminal frame already
   accepted prevents another attach. Exactly one live writer can produce a
   terminal, including errors. A client disconnect cancels the logical job
   during any phase, even when no physical stream is active.

Add a bounded resume allowance to the gateway's upstream-progress deadline
and the node's no-progress checks. Apply it only after Router confirmation
of a live operation. No fabricated visible tokens, heartbeats that reset
client deadlines, or unbounded timeout extensions. Keep write-stall detection,
slow-reader limits, request deadline, client cancellation and visible-gap
metrics active. Transfer elapsed durations or remaining budgets, never a
remote process's `Instant`. The existing external client can still time out.

**Retry example.** Token 18 starts an atomic tool call. Token 27 is retained,
the parser has consumed 25 and published through 17. Suspend with 18–25
withheld, 26–27 pending and the parser snapshot at 17. Importing the model
restores all 27 accepted tokens exactly once. The parser receives only
26–27 as new input. If validation requests a retry at 17, rewind the model,
grammar and parser to the same legal cut using the existing next output
epoch. Never replay visible content or spend a retry merely for moving.

## Device and host residency

### Resource contracts

**Planned / future design.** Current elastic profile switching and KV extent
management use `Movability`, `StateProvider`, `ProfileSettings`, and segmented
fixed-page bindings rather than a generic residency provider. The interfaces
below outline a future generalization for arbitrary device/host resources, with
asynchronous completion through the existing runtime event loop.

```rust
enum Preservation {
    ImmutableHostCopy,   // canonical bytes are retained in a host store
    Checkpoint,          // dirty bytes need a successful save
    Rebuild,             // recipe and dependencies reproduce contents
    Scratch,             // only lifetime and initialization matter
    Fixed,               // the live session must retain this allocation
}
struct ResourceRequirement {
    id: ResourceKey,
    scope: Lifetime,       // node, session, profile, operation or request
    participants: RankSet,
    layout: LayoutDigest,
    alignment: u64,
    bytes: PerRankBytes,
    address: AddressPolicy,
    preserve: Preservation,
    depends_on: Vec<ResourceKey>,
    alias_class: Option<AliasClass>,
}
trait ResidencyProvider {
    fn describe(&self) -> ResourceCatalog;
    fn plan(&self, change: &ProfileChange, facts: &ResourceFacts) -> PlanResult;
    fn submit(&mut self, op: ResourceOp, grant: Grant) -> Result<Ticket, Reject>;
    fn poll(&mut self, budget: PollBudget, out: &mut Vec<ResourceReceipt>);
    fn cancel(&mut self, op: OperationId);
}
```

A descriptor carries a maximum size, mutable range rules, content revision,
NUMA/device affinity, ownership and allocation authority. Address policy is
relocatable, fixed in this process, or dependent on an address set that
requires invalidation. A resource may depend on weights, slot tables, shape
plans and local registrations. Validate a dependency DAG once and execute
release in reverse dependency order. Reject cycles, foreign handles and
unbounded resources. Distinguish data identity, mapping generation and use
generation. Local pointers and driver handles never cross a node boundary.

Implement owner-side states `Absent → HostReady → DevicePreparing →
DeviceReady → Withdrawing → HostReady/Absent` with independent host and
device references. Host and device may coexist. A `Failed` state retains
unresolved fences. Device users take a reference before submission and
release it on completion or proven cancellation. Host staging has its own
DMA retirement. A cancelled prepare cannot free live buffers. A mutable
object becomes evictable only after a complete compatible host copy or a
validated reconstruction recipe. The host store is keyed by immutable
identity, format, revision and tenant scope. Deduplicate immutable bytes,
charge references once and bound both pinned and pageable capacity.

For each rank and transition checkpoint calculate the peak

```text
resident non-releasable bytes
+ live old resources whose fences have not completed
+ target resources required before old release
+ transfer staging + allocator/graph/collective overhead + safety reserve
<= verified rank budget
```

Count each shared physical allocation once. Two aliases share capacity only
with a lifetime proof covering all streams, graph replays and asynchronous
consumers. Include per-NUMA host, pinned, registration and transfer credits
in the same preflight. Compare to both the configured cap and measured
allocator headroom. A virtual reservation saves no physical bytes on its own.
The activation peak matters even if both endpoint profiles fit separately.

### Symmetric profile activation

The [DeepSeek-V4.1 adapter](../reference/configuration.md#symmetric-pd-launch)
prepares both roles in one Step session. The assigned role selects the
initial resident resources. Both directions use the same negotiated
[profile control](../../crates/keel-engine-protocol/ELASTIC.md).
The profile activation RPC itself executes after the replica drains (including
outstanding slot releases, media work and transfers), polling the control reply
while sibling replicas and heartbeats continue. On an in-place P/D role change,
the router runs [live request transfer](../components/qos.md#live-request-transfer)
first to evacuate compatible incumbents; incompatible incumbents still drain in
place before profile activation runs.

| Resident role | Rows | Members | Required readiness |
|---|---:|---:|---|
| Produce | 16,384 | 256 | Text Prefill and Vision |
| Consume | 2,048 | 512 | Decode and Decode graphs |

With CUDA VMM offload active, the engine keeps the host graph definition
(`cudaGraph_t`) and the virtual addresses used at capture. After fencing
replay it calls `cudaGraphExecDestroy` and releases inactive graph storage
with `cuMemUnmap` and `cuMemRelease`. The immutable host copy of FP8 Vision
weights (ViT and aligner) remains in `HostReady`. Vision graph buffers and
embedding cache storage can leave the device during Decode. Wake restores
the mappings and weights and instantiates the saved graphs at the original
addresses without recapture. The Prefill path includes Stage-2 graphs.
The KV base and its RDMA registrations stay attached across both changes.

The engine owns the rank-wide transition. The node checks the session,
generations, modes, shapes, limits and readiness before
[publication](../protocols/control-plane.md). Verify host capacity, device
residency, graph capture counters and switch latency on the target hardware.
The CPU mock exercises the control path only.

### Transition protocol

The operation belongs to a compatible pool and a single replica or atomic
placement group. An operation has an expected role generation, base identity,
source and target profiles, policy revision and monotonically increasing ID.
Reserve resources in stable device/rank order without holding locks over I/O.

| Stage | Required behavior |
|---|---|
| Plan | Check ownership, routes after removal, affected requests, capability intersections, capture budgets, transfer ETA and rollback feasibility. Pre-stage immutable host bytes or compile artifacts while the old profile still serves. |
| Close | Revalidate and reserve affected jobs atomically. Stop new old-role grants and remove donor capacity once. Pending incoming capacity remains unavailable. Snapshot and evacuate requests through the movement protocol. |
| Fence | Wait only for affected tickets, callbacks, graph launches, prefix readers and transport owners. Reconcile page accounting. Keep an idle resource pinned if a remote writer is unresolved. |
| Prepare | Stage new mappings, import weights, bind components, select batch and graph policies, validate every rank. Prepare must not damage the still-advertised profile. Provide an explicit destructive boundary if overlap does not fit. |
| Commit | Node installs the profile and returns a receipt bound to the current engine session, including limits and readiness on every rank. Router validates and publishes role, generation, routes, limits and accounting in one turn. Repeated commands return the recorded receipt. |
| Expand | Additional prepared features become visible in later profile generations. Admission revalidates the selected generation at the node. A partial profile must meet the loan's declared minimum useful capacity. |
| Retire | Release old device and host references behind final fences. Reconcile measured bytes and clear pending resources before another conflicting transition. |

Currently, both `Replica::start_profile_change`
([`crates/keel-engine/src/replica/profile.rs`](../../crates/keel-engine/src/replica/profile.rs))
and `NodeMaster::on_set_replica_role`
([`crates/keel-node/src/master.rs`](../../crates/keel-node/src/master.rs))
require the replica to be quiescent with all sequence slots free before
activating a new role profile (after live request transfer evacuates
compatible incumbents). **Planned future coexistence:** allowing a minimal
compatible profile during evacuation — or scoping the quiescence check only to
the resources being changed rather than calling `Replica::quiescent` across
unrelated jobs — requires explicit engine support for concurrent old and new
work with combined budgets and preserved lease roles, while keeping the global
barrier for session replacement and legacy operations.

A target profile includes **both** limits and active scheduling behavior.
Install the selected physical row cap, per-request chunk policy, supported
mixed modes, speculative schedule, graph availability, auxiliary gates and
role-scoped component bindings. Apply runtime overrides as a bounded
intersection. Restoring a D with P tuning or advertising an unprepared
shape is a protocol violation. Ensure batch tuning, recovery, admission,
simulation and replacement all derive limits from the same ready profile.

Keep two commit records. A request ownership change survives an aborted
profile change. Before the destructive boundary, release candidate resources
and reopen the previous profile after checking its receipts. After that
boundary, rebuild the last verified profile from retained host images, or
publish a smaller admissible profile under a new generation. If neither is
possible, quarantine that replica, remove its pending capacity and continue
servicing migrated jobs elsewhere. Never report the old limits on the
strength of a saved configuration alone.

### Elastic KV storage

The managed Step path supports one optional tail per fixed EveryPage
plane. [Role budgets](../reference/configuration.md#symmetric-pd-launch)
select the base and total. For a plane stride S and allocation granularity G,
the physical slot step is G / gcd(G, S). Multiply by the number of rank
groups and take the least common multiple across ranks, planes and kinds.
At 2 MiB granularity a 2,176-byte stride requires 16,384 slots. Both
endpoints round down, so plane starts and tails align without stride padding.

Each plane uses separate base and tail allocations so that both processes
can map each complete CUDA handle at offset zero. The
[segmented binding contract](../../crates/keel-engine-protocol/ELASTIC.md#segmented-kv-bindings)
defines FD ordering and per-plane receipts.

The node reserves the full address range and binds only the base before
Prepare. Initial Decode startup may expand synchronously before registration.
A live Prefill to Decode switch has two phases.

1. After resident profile activation the node acknowledges Decode with the
   existing base capacity. A worker maps the extension allocations and
   registers new segments in parallel across ranks. Base requests continue
   while the worker owns all unpublished views and file descriptors.
2. After preparation the owner waits for transfers and auxiliary work and
   pauses new submissions to retire step tickets. The engine must allow
   mapping between steps with resident sequences. A cut, unretired producer
   or pending constraint can delay this boundary. The owner checks the
   session, role and physical mapping generations, sends the existing map
   RPCs and publishes the rank layouts together. It keeps the base descriptor
   alive for concurrent imports. The router opens the additional slots on
   the [expansion receipt](../protocols/control-plane.md).

Live extent changes use the engine control connection's single mutation
lane. A poll consumes at most one rank reply and submits at most one
mutation. Map, reverse-order rollback and unmap actions in one transaction
share an absolute control deadline. Waiting for an idle boundary before
consent has its own preparation budget. If prepared work cannot acquire the
boundary in time, the worker discards it and Decode keeps the base.
An uncertain submitted mutation fences the matching session. New work
cannot enter that lane while cancellation and credit messages can progress.
The owner rechecks DMA quiescence after the final rank receipt. Retirement
of the old registrations and local unmapping run on a worker. Prefill
activation waits for the engine acknowledgements and local release probes.

Drain, a different execution role, disconnect or recovery revokes the worker's
permission to commit. A tier-only Decode change on the same session transfers
pending work to the next role generation without restarting preparation.
The [control protocol](../protocols/control-plane.md) describes how the
router requests a fresh receipt if publication overlaps a transition.
Native registration may run to completion. Cleanup
drops unpublished registrations and verifies their release before local
unmap. A conflicting shrink waits for cleanup. On a partial map failure
the node rolls back every touched rank. Confirmed allocation failure or
an unapplied map with successful rollback allows base-only Decode.
Ambiguous engine or deregistration failure fences admission.

Measure admission with the applied role event. In `kv.extent_expanded`,
`prepare_us` measures background work, `map_us` and `reg_us` are the
maximum cumulative times per rank and `rpc_us` measures engine installation.
The shared-host mock exercises FD and capacity changes with a full host
backing. It cannot measure VRAM release or device contention.

For Decode to Prefill the router closes the tail, evacuates cached copies
and waits for readers, leases and transfers. With no downstream pool, it
scans the closed range, adopts available surviving copies and prunes only
dependent suffixes of unpinned paths. Independent branches and usable
base prefixes remain cached. An advancing first sweep requests another
router poll across sparse chunks. A completed sweep waits for ordinary
progress events or maintenance. The node unmaps engine tails,
publishes fresh base views and verifies registration release before
unmapping local tails and waking Prefill. If the engine unmap, registration
release or local unmap cannot be confirmed, the node quarantines the
workspace. The published base view cannot certify physical release. Both
same-generation retries and new extent changes must wait for recovery.

#### Generalization to additional extent types (planned)

The implemented segmented KV path covers one optional tail per fixed `EveryPage`
plane. The steps below describe a planned generalization to additional extent
types and byte arenas.

Split a growable workspace into a permanently addressable base and separately
owned physical extents at initialization. Give each extent independent
mapping and registration lifetimes. Keep logical slot identity and layout
stable while an extent is online. Add a range exclusion index to both
fresh-slot and recycled allocation paths, with equivalent treatment for
byte arenas. A segmented backend can instead publish several immutable
regions if its mapping/shape contract supports them. For contiguous VMM,
map aligned extents into reserved offsets and expose only committed ranges.

1. Shrink by closing selected extents to new allocation, cache hits, new
   transfers, reservations, shared writers and checkpoints. Synchronize the
   Router directory and each local view. Include plane offsets, stripes and
   paired kinds in the exclusion set. Never publish a physical page number
   above an active extent simply because it fits the original tensor shape.
2. Reclaim clean replica copies, evacuate unique cached pages under current
   retention rules and move private request state using the cut protocol.
   Preserve protected prefixes, queued seals and tombstones. A pin, detached
   tail, remote read, in-flight DMA, graph or unobserved release blocks reuse.
3. Collect drain receipts from the directory, local cache, every rank,
   peer mappings, Fabric and IPC importers. Stop publishing descriptors,
   invalidate cached descriptors and deregister RDMA keys. Wait for positive
   completion or quarantine the range. An unchanged virtual address cannot
   validate an old remote key.
4. Unmap whole mapped extents and retire all backing handles. Charge released
   bytes only after the allocator observes reclamation. Reassignment to
   scratch requires zero outstanding readers and an initialization policy.
5. Grow by reserving the physical budget first, mapping, setting access,
   initializing, registering new transport descriptors and refreshing all
   rank views. Publish fresh region/mapping generations atomically and
   invalidate stale mirrors and graph bindings before serving.

Extend [page evacuation](../components/pages.md#reclaim-and-evacuation),
[GPU backing](../../crates/keel-engine/src/kv_pool.rs) and
[transport ownership](../components/transport.md) together. A lower
`max_admitted_kv_pages` only changes admission. Reclaiming unused directory
entries alone does not free a GPU allocation.

## Adapter and engine implementation

### Reusable custom layer

[`crates/keel-models/src/custom/`](../../crates/keel-models/src/custom/mod.rs)
currently provides `checkpoint`, `vllm`, `native_vllm`, and `native_sglang`.
The table below outlines **planned future helper modules** alongside
[custom/vllm.rs](../../crates/keel-models/src/custom/vllm.rs) and
[custom/native_vllm.rs](../../crates/keel-models/src/custom/native_vllm.rs),
keeping checkpoint-file loading separate from execution snapshots.

| Planned module | Public responsibilities |
|---|---|
| `custom::profile` | Compose `ProfileSpec` from existing launch, batch and component declarations. Emit validated per-direction capability requirements, minimum useful profiles, profile digests and receipt checks. |
| `custom::residency` | Builders for immutable host images, stageable buffers, regeneration procedures, extent sets, graph dependency sets, per-rank budgets, release order and compensation. Bind a provider through `Deployment` and `SessionLauncher`. |
| `custom::continuation` | Register named state providers and portable/import/replay codecs. Assemble a manifest from declared participants, enforce completeness, compatibility and unique ownership, and translate portable records to negotiated schemas. |
| `custom::vllm` | Common argument and environment projection, extension negotiation, transport of bounded descriptors and rank receipt aggregation. Provide a helper for a Python backend without requiring a specific model class. |

An adapter supplies a profile builder, transition plan, compatibility key,
state codecs and latency estimates. The builder is pure over the selected
plan and hardware. Actual operations use asynchronous providers. Keep the
existing `role_restart_plan` path distinct so a minimal external deployment
still compiles with no elastic support, and verify that capability rejection
and operation ordering work for an external backend registered without `custom`.

Each migratable Rust component implements [`StateProvider`](../../crates/keel-engine/src/component.rs):

```rust
pub trait StateProvider: Send {
    fn contract(&self, phase: CutPhase) -> Movability;
    fn estimate(&self, seq: u64) -> u64;
    fn settle(&mut self, seq: u64) -> Result<bool, RejectReason>;
    fn freeze(&mut self, seq: u64) -> Result<Vec<u8>, RejectReason>;
    fn restore(&mut self, manifest: &CheckpointManifest, bytes: &[u8])
        -> Result<(), RejectReason>;
}
```

A provider finishes all callbacks touching the selected sequence before
returning `Ok(true)` from `settle`. `freeze` is a repeatable read at a settled
cut, `restore` reserves inactive state without activating the slot, and
`on_seq_end` releases inactive state even after failure. All required providers
in the manifest must agree on the cut. Preserve normal `on_submitted`,
`on_not_submitted` and `on_seq_end` invariants. A successful move releases one
physical sequence without finishing the logical request.

### Wire changes and compatibility

- Link movement and writer handover use versioned message families in
  [`keel-router/src/wire/elastic.rs`](../../crates/keel-router/src/wire/elastic.rs),
  [`keel-node/src/stream_bridge.rs`](../../crates/keel-node/src/stream_bridge.rs),
  and [`keel-gateway/src/ingress/writer.rs`](../../crates/keel-gateway/src/ingress/writer.rs):
  `router.elastic.command` v2, `router.elastic.receipt` v2,
  `router.elastic.writer` v1, `router.elastic.check_writer_source` v1,
  `gateway.elastic.seal_pending_writer`, `SEAL_WRITER`, `ATTACH_WRITER`, and
  `WRITER_ATTACHED`. Support is advertised independently at Gateway, Router,
  node (`keel.node.elastic_move.v2`) and engine, disabling a direction when any
  required peer lacks it without changing v1 role ACKs, ordinary stream heads
  or `FINISH_LEASE`.
- On local IPC, the [extension registry](../protocols/engine-extensions.md)
  ([`crates/keel-engine-protocol/src/ext.rs`](../../crates/keel-engine-protocol/src/ext.rs),
  [`ELASTIC.md`](../../crates/keel-engine-protocol/ELASTIC.md)) defines the
  negotiated records: `std.slot_freeze`, `std.cut_receipt`,
  `std.resume_manifest`, `std.cut_receipt_fd`, `std.resume_manifest_fd`,
  `std.slot_activate`, `std.slot_thaw`, `std.profile_activation`,
  `std.kv_extent_map`, and `std.kv_extent_unmap`. Bulk cut payloads transfer
  via sealed memfds (`SCM_RIGHTS`) rather than overloading the inline JSON
  envelope. Do not reinterpret `handoff=true` as a general pause or accept an
  incomplete history on restore.
- `ExtCall` carries negotiated cold control operations while active step
  progress stays asynchronous, ordered by the slot's actual ticket fence.
  Mapping mutations serialize on the coordinator. Per-token framing remains
  unchanged, and bulk payloads stay within the memfd bounds rather than
  exceeding the 4 MiB `CTRL_MAX_BODY_BYTES` frame limit or the 64-FD
  `CTRL_MAX_FDS` limit.
- Maintain `core_v1.json`, generated C layout and Rust/Python constants
  when the core format changes. Incompatible core changes need a new
  negotiated version and matching Hello digest or a clean rejection.
  Extension-only changes retain the core digest and add schema fixtures.
  Update Rust client/slave, mock, C consumers, the standalone SDK
  (`python/keel_engine/ipc/{protocol,codec}.py`), and the vLLM overlay's pure
  and compiled codecs (`engines/vllm/keel/ipc/{protocol,codec}.py`,
  `engines/vllm/keel/ipc/_fast_ipc.c`) together. Use portable schema identities
  on Link and resolve dense local IDs independently on import.

### vLLM overlay and the reference adapter

**Python engine runtime (`engines/vllm/keel/`).** The vLLM overlay implements
elastic cut and profile support across `engines/vllm/keel/runtime/engine_base.py`
(`ElasticEngine`, inherited by `KeelModelEngine`), `runtime/coordinator.py`,
`runtime/tp_worker.py`, and the elastic modules `runtime/elastic.py`,
`runtime/elastic_wire.py`, `runtime/elastic_media.py`,
`runtime/elastic_ranks.py`, and `runtime/elastic_bulk.py`. (The standalone SDK
under `python/keel_engine/runtime/` provides the lighter `coordinator.py`,
`engine_base.py`, `extensions.py`, and `request_engine.py` surface without the
vLLM step/TP runtime.) Every rank validates the same ordered operation and
profile digest before issuing collectives, coordinating execution and resource
streams with events so no rank independently skips a collective. The
coordinator aggregates validation, allocation, write and activation receipts;
the first rank failure prevents activation and schedules idempotent cleanup on
all ranks.

`engines/vllm/keel/runtime/slot_table.py::SlotTable.restore` supports staged
inactive imports (`staged_inactive`, `portable_state`, `retained_only`,
`program`), verifying ranges before updating installed state.
`engines/vllm/keel/runtime/step.py` rejects references to `staged_inactive` or
`frozen` slots and rolls back staged mutations on failure while preserving
vectorized processing for normal work. Base offer generation in
`engines/vllm/keel/runtime/engine_base.py` defaults to `exact_resume=False`;
concrete adapters (such as `engines/vllm/keel/models/deepseek_v41/contract.py`)
opt into `exact_resume=True` only when fixed-page layout and extension
prerequisites are met.

**Constrained generation.** An exact-resume advertisement is necessary
for migration. The owner must also fence compilation and mask work, verify
the portable matcher state and restore the output history at the cut.

For live constrained transfer, compilation, parser state and matcher state are
managed as three separate owners:

1. Transfer the canonical constraint spec and activation policy, grammar
   format, compiler/options/build fingerprint, tokenizer and vocabulary
   identities, cache digest, pending compile status and required artifact
   version. Resolve an identical existing compiled entry on the target,
   import a validated portable compiled artifact when supported, or
   single-flight the same compilation there. Move compilation intent and
   results, never a future or a native pointer, and preserve any terminal
   compilation error.
2. `engines/vllm/keel/runtime/grammar.py` exposes `_portable_cursor`,
   `export_portable`, and `import_portable` alongside
   `engines/vllm/keel/runtime/grammar_codec.py`, and
   `engines/vllm/keel/models/deepseek_v41/constraint_device.py` provides
   `restore_plan_cursor`. Portable cursors preserve matcher acceptance history,
   grammar activation boundary, partial trigger, reasoning budget, control
   gate, allowed-token policy, fallback path, accepted count, rollback
   capability and mutation epoch, rebuilding the matcher from the activation
   point without double-feeding history already replayed by `SlotTable.restore`
   and validating the next mask and finish eligibility before activation.
3. Fence old async mask work and shared arena users. Allocate fresh local
   slots and generations for CPU matcher, device FSM, mask buffers and
   verify arenas. Invalidate stale forced-token and draft hints. Preserve
   the chosen host/device grammar semantics, including triggered constraints
   that have not yet activated. Application parser state moves independently.

**DeepSeek-V4.1 specifics.** Concrete recipes live in
`crates/keel-models/src/deepseek_v41/` and
`engines/vllm/keel/models/deepseek_v41/` only:

- `crates/keel-models/src/deepseek_v41/{deployment,serving,replay,constraint,output,tool_plan}.rs`
  declare the envelope, active batch policy, supported cuts, data precision,
  restore proof, model records and DSML tool plans. Keep the reference
  adapter's role limits and numerical choices out of `keel-qos`.
- `engines/vllm/keel/models/deepseek_v41/contract.py` (`save_state` /
  `restore_state`) handles partial prompt and ongoing generation cuts
  (`cut_meta`, `ws.export_cut`, `sampling.portable_draw_position`,
  `ext["portable"]`, `_restore_cut`) in addition to SWA handoff and frontier
  snapshots. `engines/vllm/keel/models/deepseek_v41/workspace.py`
  (`export_cuts`/`export_cut`/`prepare_cut`/`backup_cut`) preserves per-group
  SWA coverage, valid windows and headers, partial MLA/Indexer pages, draft
  state, late-stage boundaries, page-table mirrors and envelope validity,
  keeping Engram lookback at the exact consumed cursor.
  `engines/vllm/keel/models/deepseek_v41/sampling.py`
  (`portable_draw_position`) exports the real sampler cursor after speculative
  acceptance/rejection including skipped draws, penalties and pending score.
  Include suffix drafter or `dspark.py` state whenever it changes future draws.
- `engines/vllm/keel/models/deepseek_v41/{constraint_device,constraint_plan,sampling,spec_verify}.py`
  require matching device state, token histories and RNG semantics; any
  unrepresentable combination is rejected before freeze. Full hardware
  validation of ongoing constrained streams (including the general XGrammar
  fallback) remains a deployment release gate.
- `engines/vllm/keel/models/deepseek_v41/{engine,graph_precapture,stage2_graph,vision}.py`
  own the role recipes. Full P targets 16K rows with its negotiated Late
  policy; D targets the calibrated batch sizes, graph buckets and adaptive
  draft widths. A text-only P may come online with a smaller reported step cap.
  Publish image readiness separately, and ensure a restored D recovers its
  graph policy before being priced as a fully prepared D.

### Graph and weight lifecycle

Keep one immutable host image per compatible weight representation where
sharing is allowed. Pack, quantize and validate the image during startup or
pre-staging. Use NUMA-local staging, asynchronous H2D and per-rank completion.
For D→P, stop growth into selected KV extents, free them safely and prepare
the large prompt workspace. Load ViT, aligner, image tokens, per-layer
visual biases and device tables. Account for protected embeddings, auxiliary
streams and graph scratch. Leave image admission closed until all ranks
and component ports acknowledge. For P→D, fence image users before eviction,
prepare the Decode graph set and expand KV only after successful mapping.
If no images can safely be admitted, keep an eligible Vision producer elsewhere.

Treat capture recipe, optional retained graph definition, executable instance,
static inputs/outputs, graph-private pool, library scratch and any captured
collectives as separate resources. An executable graph is process-local.
Do not serialize it into host checkpoint bytes. Capture once where safe,
retain a definition or recipe, instantiate/upload selected executable sets
before opening them, and rebuild when binding dependencies change. Account
for allocator and driver retention after destruction. Graph count alone
does not predict reclaimable bytes.

`engines/vllm/keel/models/deepseek_v41/engine.py::bind_region` invalidates
captured graphs on relevant KV rebinds. Preserve this behavior until an
address-stability contract has passed hardware validation. Include device, context, communicator, layout,
slot capacity, all captured allocation addresses, shape, variant, precision,
kernel build and mapping compatibility in the dependency check. Unchanged
VA alone is insufficient. Fence every replay before unmapping. Warm maximum
shared scratch before capture. Capture with isolated dummy pages, never a
live request's populated page. Retain the old graph until its last replay
and all captured tensors retire. Never overlap aliased scratch across
streams without a proven order. Consult the [CUDA graph API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html),
[CUDA virtual memory API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__VA.html)
and [PyTorch graph memory rules](https://docs.pytorch.org/docs/main/notes/cuda.html#graph-memory-management).

Require measurements for each candidate profile. Compare keeping frequent
graphs resident, retaining definitions with lazy instantiation and rebuilding
from a recipe. Choose per family. Measure whether changing residency is
worthwhile once TP synchronization, allocator retention and time to first
useful work are included. If live coexistence cannot fit, keep a smaller
certified profile or decline the move before disturbing requests.

## Loan policy

### One planner and two loan directions

Extend [QosPlanner](../../crates/keel-qos/src/qos/planner.rs),
[ResourcePolicy](../../crates/keel-router/src/resource.rs) and
[resource application](../../crates/keel-router/src/router/capacity.rs).
Use the existing compatible model and cache pool partition, both directed
placement checks and one capacity ledger across overlapping routes. Keep
the ungrouped `RoleBalancer` mutually exclusive with grouped QoS. Within
the grouped planner select one P/D implementation. The existing P/D
heuristic cannot issue moves in parallel with the new policy.

```text
base P ── idle supply slot i ──> D(tier[i]) ── recall ──> same base P
base D(t) ── sustained P demand ──> P ── return ──> same base D(t)
base D(t) ── existing tier loan ──> D(u) ── return ──> same base D(t)
```

Store a Router-owned `Loan` with ID, pool, immutable source identity and
base role/tier/slots, profile, original locks/limits, policy revision,
direction, target, optional sequence index, generation, decision reason,
reserved credits, deadlines and current phase. A placement has at most
one loan, including pending operations. Never chain loans, lend a borrowed
decoder elsewhere or convert a borrowed P into a different tier on return.
A normal loan never uses `adopt_current`. Retain the base slot through
returns. Preserve inherited state in runtime policy replacement.

Existing `allow_borrow`, `allow_lend`, `borrow_from`, `preempt_order` and
automatic resource locks authorize D tier operations today. Preserve those
meanings. Explicit new opt-ins below control participation in P/D moves.
Always honor general `allow_lend=false` for a D donating to P, physical
placement restrictions, manual limits, role lock and preemptibility.
A tier-only lock prevents a tier change. Preserve an explicitly protected
tier by excluding its locked replicas from automatic P/D moves too.
Count P→D against the destination's total borrowed ceiling and P/D slot
cap. An explicit `max_borrowed_replicas=0` vetoes inbound loans. The
new `accept_idle_prefill` can explicitly enable a P-origin loan where
borrowing another D tier is disabled. A D donor's ability to lend does
not require permission to borrow from other groups.

### Configuration

See the [configuration reference](../reference/configuration.md#elastic-prefill-and-decode-loans)
for the full `[router.qos.rebalance.elastic]` schema and defaults. The example
below shows an illustrative managed TOML configuration (the defaults for
`max_pause_ms`, `max_parked_requests`, `max_parked_bytes`, and
`min_progress_between_moves` are `15000`, `32`, `1073741824` (1 GiB), and `16`,
respectively). Run the policy fixture against its projected decisions, and set
`mode = "enforce"` only for actual loan execution. The elastic block is
optional and defaults off; use `router.qos` prefixes only in the managed form.

```toml
[router.qos.rebalance]
enabled = true
pd_balance = true
restart_on_pd_change = false
min_prefill_replicas = 3
sustain_ms = 2000
cooldown_ms = 30000

[router.qos.rebalance.elastic]
enabled = true
mode = "observe"
idle_decode_order = ["fast", "standard", "fast"]
protect_order = ["standard", "fast"]
max_decode_to_prefill = 1
min_prefill_backlog_ms = 500
idle_backlog_ms = 50
idle_hold_ms = 60000
min_loan_ms = 120000
return_cooldown_ms = 180000
min_progress_between_moves = 16
max_pause_ms = 30000            # illustrative; default is 15000
max_parked_requests = 128       # illustrative; default is 32
max_parked_bytes = 68719476736  # illustrative; default is 1073741824 (1 GiB)

[[router.qos.groups]]
tier = "fast"
prefill.share = 4
decode.preempt_batch = 48
decode.queue_batch = 96
decode.pd_lend_below_batch = 24
borrowing.min_replicas = 3
borrowing.allow_lend = true
borrowing.accept_idle_prefill = true
borrowing.max_borrowed_replicas = 3

[[router.qos.groups]]
tier = "standard"
prefill.share = 6
decode.preempt_batch = 128
decode.queue_batch = 512
decode.pd_lend_below_batch = 64
borrowing.min_replicas = 1
borrowing.allow_lend = true
borrowing.accept_idle_prefill = true
borrowing.max_borrowed_replicas = 1

[[router.qos.groups]]
tier = "welfare"
prefill.share = 1
decode.preempt_batch = 128
borrowing.min_replicas = 1
borrowing.allow_lend = false
borrowing.accept_idle_prefill = false
```

Use a positive integer for `pd_lend_below_batch` in units of active or
reserved **sequences per serving decoder**. Omission disables donation.
Reject zero and values above the configured normal ceiling. Keep
`preempt_batch`, `queue_batch`, `return_batch` and `prefill.share` independent.
The named tier must occur in `protect_order` to donate. Order is most
protected first, so iterate **in reverse**. Reject duplicate protection
entries. Repeated idle sequence entries are intentional. Empty lists
disable their individual direction. Validation rejects unknown tiers,
`elastic.enabled = true` combined with `restart_on_pd_change = true`
(regardless of `mode`), `idle_backlog_ms >= min_prefill_backlog_ms`,
conflicting planner ownership, and out-of-range or overflowing limits
(`max_pause_ms` outside `1..=30000`, `max_parked_requests` outside `1..=4096`,
`max_parked_bytes` outside `1..=2^48`, or `min_progress_between_moves == 0`);
omitted fields receive their serde defaults. Validate at startup and runtime.
Disabling new loans leaves outstanding loans on a controlled return path.

### Load and threshold

For a service domain and tier t, let S be healthy online D replicas
currently serving t with positive normal capacity. Exclude pending,
draining and unavailable capacity. Include a locked serving replica in
the denominator if it actually serves traffic. It cannot be selected as
a donor. Dynamic capacity shared across producer pools must be spent once.

- On each member derive occupied seats from the union of executing D
  requests, prepared D leases and allocated incoming resume reservations.
  Account for old-tier users that still occupy physical seats. Reconcile
  heartbeat and Router observations by lease. If only the two aggregates
  are available, use the conservative maximum of effective and charged
  seats under the existing reservation accounting. Do not sum duplicated
  reservations. Reject stale or inconsistent snapshots.
- Let `A` be the sum of occupied seats and `N = |S|`. Test
  `N > 0 && A < N * pd_lend_below_batch` with widened integer arithmetic.
  Equality protects the tier. This is the **current cross-replica mean**.
  Every observation must satisfy it for the sustain interval. No implicit
  time average or division by expanded peak capacity.
- For each candidate decoder, `Load::can_remove` checks the serving floor
  (`serving >= min_replicas + (cap.normal > 0)`), zero Decode queue
  (`waiting == 0`), and remaining protected seats
  (`protected_seats - seats(cap.normal) >= physical_decodes + arrivals()`,
  where `seats = normal.min(return_batch)`), accounting for incumbents,
  queued handoffs and unbound arrivals without counting expanded emergency
  `queue_batch` capacity. For producer exports, `can_spare_p` checks
  `can_swap_pd`, `can_decode`, the Prefill floor, and the last Vision
  producer. See [elastic loans](../components/qos.md#elastic-loans).
- Keep at least the configured serving floor and a viable route for each
  admitted request, including the last compatible image producer, local
  hybrid continuation and handoff class. Check both the **transition**
  and the projected end state. A queued target or an engine warming up
  contributes zero before the corresponding ACK.

Example with four fast D replicas and threshold 24. At 95 incumbent seats
the threshold passes. Removing one leaves 144 normal seats before safety
margins. At 96 the threshold fails. With three fast replicas and a floor
of three, even zero occupancy fails the donor check. In both failures try
standard next. Never fall through to welfare when it is absent from the list.

### P pressure, idle slots and returns

Measure two quantities per compatible pool in microseconds. Let `Q` be
eligible queued Prefill work, including parked prompt continuations. For
each producer `r`, estimate each live lease's remaining cost `w` using the
producer's span estimator at `prompt - remaining`. Remaining rows include
submitted rows. Count them once and omit completed Vision preparation.

* **Expansion** uses `Q + Σᵣ (sum(Eᵣ) − max(Eᵣ))`, with an empty maximum
  of zero. A live Decode binding already owns its seat. For unbound requests,
  visit producer leases in ascending ID order across pools. At the selected
  destination, test for a serving route, no Decode queue and a free normal
  seat **before** charging that arrival. Count every arrival for Decode
  protection, including overflow. Queued prompts see the remaining headroom.
  With 50 free seats and 61 unbound arrivals, up to 50 qualify and all 61
  count toward Decode demand. Only runnable remote Prefills with a binding
  or a projected seat enter `Eᵣ`. Exclude loading and importing leases.
  Retain one longest prompt per producer, preferring Vision on ties. The
  remaining prompts determine whether a text-only donor can help.
* **Idle detection** uses `Q + Σᵣ sum(all remaining w on r)`. Include single
  prompts, loading leases, parked imports, local Hybrid work and work
  blocked on Decode. Compute belongs to the serving producer's pool even
  when its destination belongs to another pool. Draining, pending and
  unavailable producers contribute no compute to the serving pool.
  Require no eligible queued or excess work and choose only a producer with no
  remaining Prefill compute for an idle loan or idle return. A donor tier
  reclaiming its decoder under pressure follows the separate safety checks.

Two one-second prompts on one producer contribute one second of excess.
On separate producers they contribute zero. A ten-second prompt sharing a
producer with a 100 ms prompt contributes only 100 ms of excess. This estimates
parallelizable demand. It cannot predict FIFO delay or guarantee that admitted
requests migrate to newly available capacity. Use the owner's monotonic clock
for both holds. A change in queue ownership alone does not reset a hold when
the corresponding condition remains true.

```text
At a pool decision:
  reconcile pending moves, failures, reservations and current policy
  handle explicit lifecycle constraints and mandatory safe recalls
  if P/D movement in progress: prohibit another P/D decision
  if eligible queue or excess work and expansion >= high continuously for sustain_ms:
      recall one outstanding base-P loan before borrowing any base D
      otherwise try a safe donor in reverse protect_order
      if none is safe: leave queued and report reasons
  else if outstanding work <= low, no eligible P wait, and removal remains safe
          continuously for idle_hold_ms:
      return one borrowed D to its own tier before exporting any base P
      otherwise try the earliest available idle_decode_order slot
  otherwise retain placement
  arbitrate with existing Decode-tier actions using one reservation ledger
```

- Use the earliest **eligible** unoccupied index in the configured idle
  sequence. Keep a persistent slot map per pool.
  Reserve the index on proposal, consume on ACK and free only after return
  or confirmed abort. A healthy permitted tier may receive a spare P even
  when that tier has no backlog. A missing, disabled or capped destination
  leaves a hole. Try the next eligible index and fill the hole first next
  time. Never wrap or lend beyond the list. With three spare producers the
  example allocates fast, standard, fast. With only two spare, the third
  entry remains empty.
- After the `idle_lend` ACK, rank the producer's Decode seats alongside
  the tier's other seats using the same [placement costs](../components/qos.md#decode-placement-costs).
  The tier's `return_hold_ms` does not apply to this loan. A safe recall
  can start with active streams and use [live transfer](../components/qos.md#live-request-transfer).
- Under renewed P demand use the [drain ranking](../components/qos.md#elastic-loans)
  among safe recalls. Reverse slot order breaks ties in drain burden.
  When a recall is temporarily unsafe, stop further lending,
  expose the blocker and evaluate the next safe recall. Avoid simultaneous
  opposite-direction P/D loans except to restore a missing producer or Vision
  route when no safe recall can provide it. The usual donor floors, demand
  checks and loan cap apply to this exception. An expiring or overloaded original D
  tier can request an early return of its own lent D when P remains viable.
  If no safe move exists, keep the queue and trigger operator diagnostics.
- Within the first eligible donor tier, the planner picks the minimum by
  `(window.drain_rank(w), w.id)`: preferring zero seats/holds first, then
  fewer non-releasable holds (`seats - releasable`), fewer releasable
  reservations (`reserved - releasable`), fewer total reservations, and
  shortest `longest_bound_rows`, with stable replica ID breaking ties (see
  [elastic loans](../components/qos.md#elastic-loans)). The current ranking
  does not predict remaining generated tokens. **Planned future planner
  enhancements:** incorporating ready-profile readiness, state export bytes,
  reusable destination pages, effective bandwidth, residency delta,
  bounded-horizon backlog comparisons, residual-lifetime pricing for legacy
  drains, and measured transition feedback by profile pair.
- Apply sustain, minimum residence and cooldown with monotonic timestamps.
  Start minimum residence when the first usable target capacity is published.
  A return starts the return cooldown. Missing-route emergencies may bypass
  timing only, with a recorded reason. Enforce a single pending P/D operation
  per compatible pool and at most one new move per pass. Existing independent
  D tier moves can proceed only if the same projected ledger proves that
  both decisions remain safe. Give recovery of a missing route and recall
  priority over optional scale-out. Keep separate tier and P/D clocks.
- The Router serializes manual, lifecycle and automatic actions. An operator
  can freeze new moves, recall a loan, or explicitly adopt its acknowledged
  placement. Reject conflicting base adoption, resource edits and role moves
  with the active operation ID. A forced loss fences the affected identities.
  Preserve order indexes and thresholds across unrelated edits. If a live
  list edit would reinterpret an occupied index, reject it until the loan
  returns or is adopted. Reevaluate uncommitted proposals under a new revision.
  Never infer original ownership from a changed list.

### Worked placement trace

Start at `5 P / 4 fast / 6 standard / 1 welfare` with no loans. Suppose
all other safety and benefit checks pass.

| Event | Counts P / fast / standard / welfare | Ownership |
|---|---|---|
| P backlog sustained, fast mean 8 and standard mean 30 | 6 / 3 / 6 / 1 | One base fast replica lends to P. |
| P cools and minimum hold expires | 5 / 4 / 6 / 1 | The same replica returns to fast. |
| Sustained low pressure permits two successive exports | 3 / 5 / 7 / 1 | Base P slots 0 and 1 serve fast and standard. The floor blocks slot 2. |
| P demand returns | 4 / 5 / 6 / 1 | Recall slot 1 from standard. |
| Demand persists past the next decision | 5 / 4 / 6 / 1 | Recall slot 0 from fast. |
| Fast mean 24, standard mean 30, P still short | 6 / 4 / 5 / 1 | Fast fails equality. Borrow one standard D. |
| Both donor means at their limits with no existing loan | unchanged | Record threshold vetoes. Leave work in the ordinary queue. |

The last row is an independent negative case. In all rows the base counts
remain 5 / 4 / 6 / 1. P compute shares are unchanged by any of these moves.

## Operations and failure handling

### Accounting and timers

Use the router's monotonic clock for phase comparisons. The
`elastic_reserve_seconds` histogram ends at the source reservation receipt.
`elastic_freeze_seconds` includes the source output fence and publication
of immutable bytes. `elastic_install_seconds` covers a successful import
dispatch through the Ready receipt and ownership commit.
`elastic_activate_seconds` covers the commit through the first advancing
step. A terminal request can close without a separate activation receipt.
The complete `elastic_pause_seconds` also includes requeues and retries.
`elastic_freeze_retries_total` counts source rejections or thaws after a
freeze command. Use `qos.rebalance` duration to measure the full role
transition. Activation can overlap the source's change of role.


- Use a single logical job ledger for arrival, original tier, output,
  billing, terminal status and cancellation. Billing stage, prefix
  observation, first commit and finish retain their existing identities
  across moves. Keep `UsageContinuation` separate from execution state.
  Preserve the original authorized physical hit and logical credit. Neither
  copying KV nor rebuilding grammar creates new customer input or output.
- Charge every physical allocation to its actual pool, including a second
  copy during import. Release source accounting only after its retirement
  fence. Separate actual GPU service, replay work, suspended bytes and
  speculative waste. Settle outstanding predicted service against the old
  lease before forecasting the remaining suffix on the new lease. Use
  the original tier for already consumed work. New work keeps its fair
  service position after re-entry. Never count a prepared D twice.
- Preserve prompt and Decode wait indexes, absolute deadline, first arrival,
  original stream start and first-visible timestamp. Mark paused time
  explicitly. Suspend only the relevant engine stall clock for a verified
  parked job. A separate operation watchdog covers host preparation, freeze,
  copy and activation. Each wait has a reason, bounded deadline, cancellation
  event and named cleanup owner.
- Expiry before parking attempts thaw when safe. After parking, prioritize
  a compatible alternate within the original remaining budget, including
  the original replica if it can safely reopen. If no safe route exists at
  the deadline, terminate once through the gateway's legal failure path.
  An uncommitted loan may be abandoned. Never extend deadlines indefinitely.
  Fail preflight when a conservative transfer estimate already exceeds the
  remaining pause allowance.

### Decision matrix

| Fault or race | Required resolution |
|---|---|
| Insufficient staging, incompatible component, no eligible target or missing receipt capability | Refuse the proposed loan before disturbing admission. Explain the limiting resource or missing edge. |
| Source freeze races completion or retry | Terminal wins if committed. Otherwise finish the pending retry or discard the obsolete export and establish a fresh cut. Never publish a stale parser epoch. |
| Export fails before park | Fence or discard temporary copies. Thaw only while the Router still owns the old generation and the gateway accepts its explicitly reopened writer. |
| Import fails before ownership commit | Destroy the tentative allocation after transfer settlement. Retry the immutable parked checkpoint or thaw an uncommitted direct move. Preserve timer, position and billing. |
| Role plan aborted after some jobs have moved | Keep successfully transferred jobs with their new owners. Restore source eligibility only for a verified resident profile. Thaw the remaining pre-commit jobs. Do not reverse a committed output transfer as compensation. |
| Activation lost after commit | Query by operation ID and repeat activation for the same owner. A timeout provides no proof of inactivity. Before choosing another owner require a no-output/no-mutation receipt and physical fence, or a newer verified cut and matching output fence. Otherwise fail closed. |
| Source dies | Continue from a committed independent checkpoint or a confirmed new owner. Without one, preserve existing pre-publication retry rules. A partially delivered generation without an exact cut must fail once. |
| Target dies, transport hangs, or a rank fails after mutation | Withdraw capacity, classify unapplied versus uncertain, quarantine ambiguous mappings or slots and keep descriptor references. Recover through the existing supervised path only after fencing. Never recycle a live DMA target on timeout. |
| Client disconnects anywhere | Latch cancellation at the logical owner. Remove queue entries and timers, revoke both writers, fan out to source, checkpoint and candidate. Retire each live ticket once. No activation after the cancellation decision. |
| Gateway fails | The HTTP connection is gone. Cancel rather than continuing an invisible stream. On a recoverable producer link loss use the recorded seal and ownership receipts. |
| Master replacement or node re-registration | Fence old operation IDs at the new epoch. Reconstruct only from explicit durable authority if implemented. Otherwise quiesce old sessions, fail affected work and reconcile inventory before new lending. A reused replica ID conveys no loan rights. |
| Manual move, policy rollback or node drain mid-operation | Serialize on the same Router operation. Drain blocks new loans. Retain return obligations. A rollback changes future policy without retracting committed ownership, accepted output or user edits. |

No participant holds a parser lock while waiting on a gateway ACK, a page
allocator lock while waiting on a device or transport event, or a Router
owner turn while waiting for a remote operation. A rank without work still
participates in required collectives. Credit control messages independently
of bulk traffic. Bound transfer concurrency per link and reserve service for
normal handoffs. Do not starve the ACK that would release the last buffer.

### Control and telemetry

Elastic loans are exposed on the trusted admin listener alongside the ordinary
`/admin/v1/replicas/role` API (see the
[Admin API reference](../reference/admin-api.md#elastic-loan-operations)).

| Endpoint | Implemented contract |
|---|---|
| `POST /admin/v1/loans/preview` | Accepts `LoanSpec` (`operation_id` optional, `replica_id`, `expected_generation`, `role`, `tier`). Returns `donor`, `vetoes`, `target`, `projected_sequences`, `remaining_seats`, `min_prefill`, `min_decode`, and `incumbents`. No reservations. |
| `POST /admin/v1/loans` | Accepts `LoanSpec` (nonempty `operation_id`), revalidates under the Router owner loop, and returns 202 on acceptance, 200 on matching retry, or 409 on conflict/veto. |
| `GET /admin/v1/loans` and `GET /admin/v1/loans/{id}` | Lists active obligations and up to 128 recent outcomes from the in-memory journal. Each entry returns `operation_id`, `request`, `base_role`, `base_tier`, `stage`, `generation`, `role`, `incumbents`, `active`, `moving`, `parked`, `importing`, `blocker`, and `elapsed_ms`. |
| `POST /admin/v1/loans/{id}/recall` | Recalls an active borrower when `stage == "active"`, `role_generation == expected_generation + 1`, and role/tier/node incarnation still match; otherwise returns 409. (Queued recall at a future safe boundary is planned future work.) |
| `GET /admin/v1/cluster?view=summary` | Fleet and group summary projection without full rank manifests. |

Policy modes `off`, `observe`, and `enforce` are configured via `mode` under
`[router.qos.rebalance.elastic]`. All three outer gates (`rebalance.enabled`,
`pd_balance`, and `elastic.enabled`) must be true for a non-off effective mode;
an explicit `mode = "off"` keeps the effective mode off even when `enabled = true`.
Observe computes and records decisions without mutating placement, reservations,
or live timers. An explicitly requested manual move is a separate transaction.
Use the existing runtime revision checks, validate/patch API and node
acknowledgments; array replacement preserves group obligations.

**Implemented events and metrics.** Structured events cover `qos.rebalance`
(`requested`/`applied`, including `duration_us`, `drain_us`, `delivery_us`, and
`ack_us`), `qos.rebalance_candidate`, `qos.elastic` (mode, reason, replica,
`reserved_seqs`, `role_holders`, `release_candidates`, `longest_bound_rows`,
`prefill_us`, `inflight_us`, `excess_us`, `veto`), and
`kv.extent_expanded`/`shrunk`/`expand_failed`. Movement counters and histograms
(`elastic_reserve_seconds`, `elastic_freeze_seconds`, `elastic_install_seconds`,
`elastic_activate_seconds`, `elastic_pause_seconds`,
`elastic_freeze_retries_total`, `elastic_no_exact_resume_total`,
`elastic_unsupported_layout_total`, `elastic_budget_wait_total`,
`elastic_route_wait_total`, `elastic_reservation_rejected_total`) are exported
with the `keel_` Prometheus prefix (see the [metrics reference](../reference/metrics.md)).
Request IDs, tokens, prompts, pointers, opaque records and tenant identifiers
stay out of metric labels, and manifests are redacted from normal logs.

**Planned telemetry.** Future work adds a bounded 14-stage per-loan causal
timeline (decision through final resource retirement with cross-host
correlation IDs) and additional low-cardinality counters/histograms for
forecasts versus actuals, freeze depth, grammar rebuild, peak and reclaimed
HBM, pinned host bytes, pending fences, map generation mismatches, graph hits
and fallback, and rollback/abandoned operations, plus extended WebUI/CLI/sim
views.

## Implementation and verification

### Land in dependency order

Each increment compiles with the feature disabled. New behavior stays opt-in
until all required directions and the failure matrix have passed. Keep the Rust
workspace, standalone Python SDK (`python/keel_engine/`), and vLLM overlay
(`engines/vllm/`) synchronized.

| Increment | Main edit sites | Exit evidence |
|---|---|---|
| 1. Contracts and baselines | `keel-engine-protocol/src/{generation,protocol,prepare,ext,ipc}`, `keel-scheduling`, `keel-engine/src/{runtime,component,memory}`, `keel-engine-mock`, `python/keel_engine/ipc/`, `engines/vllm/keel/ipc/` and `runtime/engine_base.py` | Version and size checks, capability downgrade, prepared versus resident facts, deterministic fault-injectable mock, unchanged disabled fast path |
| 2. Safe cuts | `keel-engine/src/{sched,journal,replica,output}`, Rust components, `engines/vllm/keel/runtime/{slot_table,step,grammar,coordinator,tp_worker}.py` | Round-trip P and D on two live mock sessions. No extra old work, double samples or leakage after a depth-two freeze. |
| 3. Output continuity | `keel-tokenize`, `keel-render`, `keel-stream`, `keel-response`, `keel-node/src/stream_bridge.rs`, `keel-gateway/src/ingress.rs`, adapter output codecs | Live HTTP connection with two physical producers. Transfer after every partial parser state and during backpressure. |
| 4. Request movement | `keel-router/src/{queue,wire,resource}` and `router/{request,admission,decode,completion,failure,retirement,io_fence,outbox}`, `keel-node/src/master`, `keel-pages`, `keel-transport`, `keel-qos/src/scheduling` | Direct transfer and host parking across nodes, queue priority, cancellation, deadlines, accounting convergence and no premature free |
| 5. Live resources | `keel-cuda`, `keel-transport/src/region.rs`, `keel-pages`, `keel-engine/src/{memory,layout,kv_pool,replica/tuning}`, `keel-node/src/launch.rs`, `keel-serving`, `custom` helpers, `python/keel_engine/ipc/cuda_vmm.py`, and `engines/vllm/keel/ipc/cuda_vmm.py` | Complete CPU-only provider and an isolated GPU proof of grow, shrink, remap, failure rollback and rank agreement |
| 6. Live role operation | `keel-router/src/router/{roles,capacity,fleet}`, `keel-router/src/cluster.rs`, `NodeMaster` and `master/{registration,tuning,recovery,moves,vision}`, registration and assignment projections | P→D and D→P during long jobs, same host processes, old-generation safety, real target limits and measured time to useful work |
| 7. Reference adapter | `crates/keel-models/src/deepseek_v41/{deployment,serving,engine,replay,constraint,output,tool_plan}.rs` and `engines/vllm/keel/models/deepseek_v41/` | Real TP4/TP8 migration with attention state, Vision, Engram, speculative and constrained output, prepared profile changes with no unintended recapture |
| 8. Controller | `keel-qos/src/qos/{settings,planner,live,capacity,policy}`, `keel-router/src/{resource,runtime_tuning}`, `keel-sim`, admin, metrics and WebUI | Replay decision fixtures and live-policy updates, then observe against a real workload with no second actuator |
| 9. Release | Cross-language compatibility fixtures (Rust, Python SDK, and vLLM overlay), configuration examples, deployment packaging and operations docs | Matched CPU and hardware evidence, operator-visible recall, single-controller handover and a tested disable/rollback plan |

Introduce two small end-to-end examples early. One runs a paged Step mock
with a partial prompt and a streamed tool call. The other uses a non-DeepSeek-V4.1
adapter with a different state layout and an unavailable direction. Keep a
negative fixture for a private Request backend. Route both through the
public factories. Implementing the monitor alone, exposing a larger row
limit alone, or supporting only pre-first-token retries leaves required
work unfinished.

### Correctness gates

| Test family | Required cases and observable assertions |
|---|---|
| Queue and fairness | In one tier present a fresh job, a blocked resume and a ready resume. Verify ready-first, bypass of the blocked item, unchanged cross-tier shares, a single successful-step boost and restored position after rejected submission. Check cancellation before dispatch, while parked and during import. |
| P cuts | Before load, partially restored below R, page boundary ±1 token, depth one and two, final sample, Early/Late split, partial image spans, shared loads, pending seal, early D binding, pull, push, pre-transfer and hybrid. Verify every page extent and pending token exactly once. |
| D cuts | First sample, ordinary Decode, speculative reject/partial/full accept, draft without verify, lookahead, suffix drafter, RNG draws, penalties, min-p, token filters, stop and length. Verify next-token eligibility, consumed state, accepted scores and terminal usage. |
| Streams | Chat, Responses and Messages, buffered and streaming, client disconnect, slow reader, cancellation during writer seal, split UTF-8, stop prefix, reasoning, atomic and incremental tools, parser rejection after migration and retry budget exhaustion. Compare the ordered event stream, IDs, visible bytes, scores, usage and single final marker to a no-move run. |
| Constraints | Cold and warm compiler, compile cancellation, pending trigger, activated grammar, host cursor, device FSM, speculative grammar rollback, delayed shared masks. Validate history, next allowed mask, activation and retry state after repeated moves. |
| Failure injection | At every message edge drop, duplicate, delay, reorder and disconnect. Test simultaneous failure of P and D, op timeout plus late ACK, rank mismatch, stale grants, output loss, failed writer attach and registration replacement. Check the decision matrix and eventual retirement. |
| Residency | Wrong rank, partial overlap, invalid FD/length, locked cache references, delayed RDMA completion, reused address with new keys, partial TP failure, allocator fragmentation, forced OOM, stale graph and capture during cancellation. Verify no stale replay, alias races, dummy-page overwrite or unaccounted reservation. |
| Policy | Threshold −1/equality/+1 using integer totals, repeated slots, disabled tier, no safe donor, slot holes, reverse recall, base adoption, simultaneous D tier preemption, early return, absent route, rejected ACK, revision changes, stale metrics, cooldown and clock jumps. Run the worked placement trace as a deterministic fixture. |
| Concurrency | Interleave freeze with parser claims, gateway cancellation and node loss. Saturate data and control queues. Exercise move-versus-recovery, release-versus-copy, resize-versus-restore, live tuning and second loans. Assert bounded queues and eventual termination or explicit fencing. |

Use deterministic recording and event permutation for the state machines.
For a finite mock trace, assert after each event that a job has at most one
publisher, at most one runnable owner and exactly one disposition. Check
every ledger returns to its baseline after terminal cleanup or retains only
identified fenced resources. Use randomized property tests for long sequences
of moves. Compare fixed-input deterministic outputs and cut histories
bit-for-bit where the backend promises it. With different batch shapes or
numerical kernels, report the numerical contract, token divergence and first
divergent state. Statistical similarity cannot excuse a duplicated draw,
lost token or broken output prefix.

### Verification commands and performance budget

Run builds and integration suites on suitable test workers as described in
[building](../development/building.md) and [testing](../development/testing.md).
`gen_schema.py --check` automatically checks the Rust constants, C header,
standalone Python SDK (`python/keel_engine/ipc/schema_constants.py`), and
embedded vLLM overlay (`engines/vllm/keel/ipc/schema_constants.py`); pass
`--vllm-root /path/to/vllm` only if verifying an external upstream vLLM
checkout that has the overlay applied. Run the isolated feature checks
separately from workspace feature unification.

```sh
python3 crates/keel-engine-protocol/scripts/gen_schema.py --check
cargo check --locked -p keel-models --no-default-features --all-targets
cargo test --locked -p keel-models --no-default-features
cargo build --locked -p keel-engine-mock
export KEEL_ENGINE_MOCK_BIN="${CARGO_TARGET_DIR:-$PWD/target}/debug/keel-engine-mock"
cargo test --locked -p keel-engine-protocol -p keel-engine -p keel-stream -p keel-response
cargo test --locked -p keel-router -p keel-node -p keel-gateway -p keel-pages
cargo test --locked -p keel-qos -p keel-scheduling -p keel-sim --all-targets
cargo test --locked -p keel-models --test serving_e2e
scripts/check-concurrency.sh stress 3
PYTHONPATH=python pytest python/tests/test_protocol_v1.py python/tests/test_sglang_adapter.py
# To run vLLM overlay tests, apply engines/vllm/apply.sh to an upstream vLLM checkout first:
# engines/vllm/apply.sh --vllm-dir /path/to/vllm
(
  cd /path/to/vllm
  uv run --no-sync python -m pytest \
    tests/keel/ipc/test_codec.py \
    tests/keel/interop/test_engine.py \
    tests/keel/interop/test_rust_wire.py \
    tests/keel/runtime/test_coordinator.py \
    tests/keel/constraints/test_triggered.py \
    tests/keel/runtime/elastic/test_grammar_resume.py
)
```

Extend these suites with the new cases. Keep Rust↔Python wire fixtures,
the C header and mock interoperability checks in CI. Exercise both the
source checkout and packaged native modules. Use isolated real hardware for
multi-node RDMA, TP collectives, HBM reuse and graph replay. Record the
build, driver, model, ranks, cache warmness, traffic and failure injection.

**Normal operation.** Make all added work proportional to affected requests
or touched resources. Use indexed membership and readiness, immutable shared
job references, cached compatibility edges, sparse movement state and events.
Use new state records only on explicit cut, profile or writer transitions.
No full request scans on each token, per-step history serialization,
new steady-state gateway round trip, global GPU synchronization or new
per-request heavyweight checkpoint allocation. Keep control JSON off the
step path. Track per-request footprint and ring traffic as well as elapsed time.

**Performance acceptance.** Compare identical traces with the previous
build, feature disabled, observe only, enabled without moves, legacy drain
and live moves. Include cold long prompts, short hot increments, mixed
context, sustained generation, Vision and grammar. For each direction
exercise idle, one long tail and loaded donors. Report P50/P95/P99, repeated
paired differences and variability. Reject a reproducible throughput or
latency regression outside measured baseline noise in steady state. Do not
hide an ordinary D throughput loss behind a faster role change. Set hardware
budgets from the measured baseline before enabling the policy.

For moves, report freeze per request, role acceptance, first useful dispatch,
time to all target features, pause duration, earliest new token, worst output
gap, jobs per second, uncached P rows per second, D tokens per second per
stream, bytes moved and occupancy peaks. A long-running donor request must
be observed continuing on another replica while the donor serves the new
role. The pause must not scale with **remaining generation length** at a
fixed transfer size. Plot time versus actual bytes transferred and compare
direct import with bounded host parking. Demonstrate idle transitions and
compare against a drained control. Run repeated borrow/return cycles with
pinned and pageable pressure and verify stable memory and registration counts.

### Enablement and rollback

1. Capture current base placements, profile and capability receipts, runtime
   revision and controller ownership. Introduce negotiation and metrics with
   all old peers ineligible. Validate cross-version failure paths first.
2. Run the simulator and observe mode against the same traces as the existing
   deployment monitor. Observe must never create a second capacity authority.
3. Validate one manual round trip with a nonempty donor on an isolated
   cluster, then both directions and a held queue under fault injection.
   Exercise reload of thresholds and explicit disable during a pending move.
4. Before production enforcement, reconcile existing loans with the external
   monitor and disable its actuator. Never let two controllers lend the same
   replica. Start with one outstanding loan per eligible pool, explicit
   donor tiers and restricted idle exports. Expand only after reviewing
   hardware and service evidence.
5. To roll back, stop new decisions, settle or cancel operations at legal
   boundaries, return temporary placements and verify that no old writer,
   checkpoint, temporary extent or loan remains. Acknowledge current
   profiles before reverting configuration. A live rollback cannot undo
   published frames or restore released resources by changing a revision.

Keep the [protocol](../protocols/engine-ipc.md), [control plane](../protocols/control-plane.md),
[configuration](../reference/configuration.md), [admin API](../reference/admin-api.md),
[metrics](../reference/metrics.md) and both adapter guides synchronized as
each capability lands. Promote only implemented behavior to the references.
