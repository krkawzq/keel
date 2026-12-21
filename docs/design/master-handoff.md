# Planned master handoff

**Design overview.** The [migration protocol](../protocols/master-migration.md)
and [DeepSeek V4.1 state inventory](../protocols/deepseek-v41-migration.md)
define the contract. See [operating a handoff](../operations/master-handoff.md) for
the opt-in implementation, limits and release verification.

Transfer one running cluster from master A to B.
Keep worker processes, model weights, physical KV, distributed groups and
accepted requests alive. After the transfer, B can upgrade the workers
one placement at a time. This requires new code on both masters and on
the participants that change control sessions.

## Contract

Separate three lifetimes. The **router** owns scheduling and resource
grants. The **gateway** owns HTTP connections and response streams. A
**colocated inference worker** owns local model and cache resources.
Before copying state, gracefully drain just the retiring host's inference
worker and its cache dependencies through [node management](../architecture/node-management.md).
Check the remaining tier, vision, preprocessing and P/D capacity. A target
host may also need CPU reservations. Neither step requires draining the
other workers. Supervise the three lifetimes independently.

There are two atomic boundaries in the primary's state history. At
`S`, capture a consistent base and start retaining every later change.
At `F`, seal A's last committed change. Transfer authority only after
B has installed all changes through `F`. B's first write is `F+1`.
No coordination by wall clock is required. There can be a short pause
with no writer. There must never be two writers.

```mermaid
sequenceDiagram
    participant A as Old router A
    participant B as Shadow router B
    participant W as Workers and gateways
    participant J as Ownership record
    B->>A: HELLO (cluster, builds, schemas, capabilities)
    A->>W: Establish passive sessions to B
    W-->>B: Confirm current identities and bindings
    A->>A: Pin snapshot S and open ordered log
    par Base
        A->>B: Checksummed snapshot chunks at S
    and Changes
        A->>B: Committed deltas S+1 onward
    end
    B-->>A: Contiguous applied position and state digest
    A->>W: Seal old command lanes and buffer new reports
    W-->>A: Last accepted command and report cut per lane
    A->>B: Final deltas through F and lane positions
    B-->>A: PREPARED(F, digest)
    A->>J: Conditional commit from A term t to B term t+1
    J-->>B: Committed ownership at F
    A->>W: Activate the committed successor with new term
    W-->>B: Activation receipts and buffered reports
    B->>B: Admit on confirmed routes and schedule
```

## Capture an actual state boundary

The [router loop](../../crates/keel-router/src/router.rs) serializes most
changes. Establish cuts between complete turns, including incoming RPCs,
scheduling, action delivery and any local rollback. Include the
[configuration mailbox](../../crates/keel-serving/src/serving/live.rs)
and asynchronous completions in that ordering. For independently owned
state, require a participant barrier and a position in the same cut.
Never serialize a live Rust object graph from another thread.

* At S, atomically retain an immutable view and the log tail. Use versioned
  chunks or copy a chunk before its first subsequent write. Include removals,
  slot reuse and allocator generations. A background sender reads the pinned
  version. Large scans or network waits must stay off the router loop.
* Record **committed mutations** as ordered batches with cluster ID,
  transfer ID, term, sequence range and schema version. Include the results
  of scheduler choices, timeouts, random allocation, transport callbacks,
  administrative changes and send failures. Re-running raw input events
  with B's clock or policy can select different replicas or slots.
  The [management journal](../../crates/keel-router/src/router/lifecycle/journal.rs)
  has bounded retention and omits most mutations.
* B stages chunks and deltas concurrently. Apply a contiguous prefix once
  the entire base is installed. Shadow application emits no commands, timers,
  billing, hooks or client replies. Acknowledge received and applied
  positions separately. Retransmit gaps and deduplicate by transfer and
  sequence. Verify per-section digests and cross-object invariants at a
  common sequence before sealing.
* A synchronously orders each batch locally. A bounded sender replicates it
  asynchronously. If snapshot memory, retained history, router latency or
  catch-up lag exceeds the configured budget, abandon the attempt while A
  still owns the cluster. Require sustained replay throughput above the
  mutation rate. This protocol assumes a live source through preparation.

## State inventory

| State | Required treatment |
| --- | --- |
| Membership and placement | Preserve logical cluster ID, node IDs, incarnations, assignments, replica epochs, role generations, execution groups, pools and mapping generations. Maintain a fresh process epoch for administrative clients. |
| [KV directory](../../crates/keel-router/src/cache.rs) | Transfer page topology, ownership, readers, pins, fills, lease tables, free space, tickets, shared waiters, source and destination fences, frontier and staging grants. Keep KV bytes at their current owners. Validate region identity with each worker. |
| Requests | Preserve P/D queues and age, active jobs, selected and retiring decoders, handoffs, cancellations, output destinations, retries, preprocessing reservations and multimodal dependencies. Include any master-resident payload still required, or pin its owner behind a temporary forwarding route. |
| Commands and replies | Preserve unsent and uncertain outbox entries, accepted command positions, per-sender input positions, deduplication results, gateway ID blocks and every ID allocator's high-water mark. Resolve or bridge pending RPCs before dropping old sessions. |
| Policies and administration | Include runtime configuration and revision, base and effective roles, loans, locks, quotas, usage history, deadlines, accounting and idempotency records. Provide versioned export/import adapters for stateful policies. Block unsupported state or settle it before S. |
| Reconstructible state | Recreate Link endpoints, descriptors, tasks, local caches and timers. Translate remaining time budgets accounting for elapsed handoff time. Revalidate peer routing and invalidate unproven descriptor caches. Never copy a native handle or raw monotonic timestamp between machines. |

The current [directory snapshot](../../crates/keel-pages/src/directory/snapshot.rs)
requires quiescence and selects persistent owners. A live migration needs a
separate format. For an initial implementation, block new topology changes,
loans, migrations and administrative writes and let existing maintenance
finish before S. Continue ordinary inference, including KV changes.

## Seal and switch

Before S, give every worker and gateway a passive session to B. Bind a
session to the transfer ID, logical participant, incarnation and term.
Only A can issue commands. New requests can wait briefly at the ingress
with bounded space, original deadlines and cancellation support.

1. Once B is nearly caught up, stop new submissions to A and stop creating
   external work there. Seal every control lane after its last command.
   A participant records which commands it accepted and promises to reject
   subsequent old-term commands, including delayed deliveries. It may
   continue running accepted work. Report the last old-lane input sequence
   and retain later reports for B. Bound the buffer and freeze duration.
2. A consumes reports through the agreed positions. Capture any resulting
   unsent actions and outstanding replies in the final batch. B reconciles
   command identities against the acceptance records. Resend only proven
   unaccepted work using the original logical command ID. Uncertain
   acceptance requires a query or deduplication at the executor.
3. At F, A stops all mutation including timers. B verifies its contiguous
   applied position, state digest, participant set and pending obligations.
   A and B must agree on the exact final manifest.
4. A single durable conditional decision changes the owner and term. A
   minimal planned-only deployment can use A's durable, irrevocable release
   record and a unique grant to B, provided every restart consults it.
   With a shared linearizable store, compare and swap the old owner and
   term against the prepared manifest. Neither design requires a remote
   write per inference event. Both require restart fencing.
5. B activates the prepared peers under the new term. Reconcile buffered
   reports before scheduling against the affected resources. Open routes
   only after activation receipts and capacity checks. A may relay delayed
   replies and cancellations by original identity. It cannot allocate,
   schedule or release resources. Retire old control sessions explicitly.

For example, a load issued by A may finish after F. B inherits its ticket
and pins. The executor reports completion over the new session with the
original ticket and operation identity. B accepts that completion exactly
once against the inherited grant. A delayed duplicate cannot free a
reused slot. A control-term change alone never proves DMA completion.

Today [peer loss](../../crates/keel-router/src/router/incoming.rs)
can retire nodes and cancel gateway jobs, and a
[worker losing its router](../../crates/keel-node/src/master/control.rs)
can fence KV. Add an explicit planned session transition. Keep unexpected
disconnect behavior intact. Preserve worker-to-worker transport sessions
only when the provider confirms their identities and outstanding grants.

## Admission, failure and upgrades

[Decode sends frames directly to the original gateway](../architecture/request-lifecycle.md).
Leave A's gateway and response mux alive for those sockets. Bind its
control path to B for existing request blocks. Give B's gateway fresh,
disjoint blocks for new traffic. Switch the stable ingress per request,
including keep-alive connections. Retire A's gateway only after streams,
preprocessing dependencies, pending RPCs and terminal accounting settle.

Before the commit, abort by recording the abort decision, reconciling
buffered reports back to A and explicitly reopening sealed lanes. If a
decision is uncertain, neither side may grant conflicting work. Resolve
the record first. After commit, recovery belongs to B. Returning to A
requires another handoff under a higher term. A peer with missing proof
stays isolated. This provides planned switching, not automatic recovery
from source loss during snapshot transfer.

Negotiate the migration schema and the live [control protocol](../protocols/control-plane.md)
independently. B must serve old workers and draining gateways through
the upgrade. Reject incompatible schema, IPC, transport or policy combinations
before S. A legacy master without capture support requires a bootstrap
release or an [isolated rollout](two-cluster-rollout.md). Once B is stable,
upgrade workers using normal drain barriers one dependency set at a time.

## Acceptance gates

First run B as a read-only verifier and compare state at repeated cuts.
Then test two masters with mock workers, long streams and a concurrent
configuration writer. Inject reordered and duplicate reports, snapshot
loss, slot reuse, a blocked outbox, early decode cancellation, timer expiry,
controller failure around commit and an old-master restart. Assert one
writer, contiguous replay, unique terminal outcomes, balanced references
and no stale command acceptance. Repeat with actual RDMA readers and
mixed releases. Measure router CPU, retained bytes, replay lag, admission
pause, first-token latency and gaps on existing streams under peak load.
