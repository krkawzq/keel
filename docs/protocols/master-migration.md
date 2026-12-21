# Master migration protocol, envelope v1

This is the normative design for planned transfer of a **single** running
cluster. See [handoff sequence](../design/master-handoff.md) and
[DeepSeek V4.1 profile](deepseek-v41-migration.md). The protocol is
independent of the Keel release number, model and engine IPC version.

**Implementation boundary.** [keel-migrate](../../crates/keel-migrate/src/lib.rs)
defines the offer, ordered state frames, validation and shadow application
interface. The [model](deepseek-v41-migration.md) owns the state profile.
The [serving controller](../../crates/keel-serving/src/serving/handoff.rs)
connects the [owner-thread adapter](../../crates/keel-router/src/router/migration.rs),
[transport](migration-transport.md), [gateway](../operations/gateway-handoff.md)
and [durable decision](../operations/master-authority.md). See the
[operational limits](../operations/master-handoff.md) before enabling it.

## Ownership

| Owner | Responsibilities |
| --- | --- |
| `keel-migrate` | Transfer identity, exact compatibility check, manifest dependencies, base and transaction order, seal validation callback. No router, model, host or runtime dependency. |
| Model deployment | Implements `Protocol`, owns family and version, binding, mandatory sections, codecs, record keys, semantic validation and conformance vectors. External adapters can define distinct profiles. |
| Components | Export logical state through model-selected adapters, report committed mutations at ownership boundaries, validate and rebuild private indices. No component may silently opt itself out. |
| Serving host | Authenticate the session, enforce resource limits, order capture, manage barriers, transfer data, own the shadow, commit authority, route ingress and supervise process lifetimes. |
| Worker and gateway | Keep the data plane running. Prepare passive sessions, deduplicate commands, buffer reports and fence old authority at the agreed lane boundaries. |

Every new stateful feature must choose a table or a non-transfer disposition,
specify who writes it, capture and restore ordering, failure semantics and
a test. Unsupported active state blocks the transfer. The default for an
unregistered plugin is rejection.

## Identity and compatibility

One session binds a logical cluster, unique transfer attempt, source
and target process epochs, current monotone authority term and base
position S. These are the `Transfer` fields. Epochs are opaque, distinct
process identities. The commit increments the term exactly once. Never
compare random epochs for freshness. An attempt is unique even after
abort. Reusing a transport session cannot change the bound attempt.

1. Authenticate both peers, compare the envelope version and profile
   family/version **before** decoding model data. Exchange the typed
   `Offer<Binding>` and require exact equality of all fields including
   section IDs, names, modes, dependencies and model binding. Validate
   against the locally compiled descriptor. Never negotiate a subset.
2. A change to the meaning of any state, mutation, ordering, key, effect
   or compatibility rule requires a new profile version. A framing change
   requires a new envelope version. Unequal versions reject incremental
   transfer even if an adapter could decode the other schema. A matching
   version alone grants no permission to serve an incompatible live peer.
3. Check actual worker and gateway capability, current topology, drain
   blockers, effective configuration and transport identities. Prebind
   passive sessions. If a fixed condition changes during capture, abort
   the attempt before commit. Safety and failure handling always take
   precedence over keeping the snapshot valid.

## Source integration contract

The deployment assembles one owner for each carried section. A shared
component can implement its local codec once and expose it to several
model profiles. The profile controls whether to include it, its key space,
version, dependencies and validation. Do not introduce a dependency from a
router, directory or runtime crate back to the bundled model.

| Owner operation | Required result |
| --- | --- |
| Preflight | Inventory every enabled component, declare blockers, compare schemas and capture costs, freeze fixed inputs and acquire holds for drained features. |
| Begin at S | Return a pinned export cursor and install an ordered change sink in the same owner turn. Stop before returning if either half fails. |
| Export part | Yield a bounded part, section identity and end marker. A slow consumer cannot block the live owner. |
| Commit mutation | Reserve a sequence, fold writes to each logical key, include effect intents, publish one complete batch and advance the position. Empty turns consume no sequence. |
| Seal at F | Finalize the participant cut, record the last batch, stop mutations and return verification evidence. |
| Release | After a durable abort restore A's ownership, or after a durable commit discard A's writer rights. Release pinned versions and the retained log only when no recovery path still consumes them. |

The ordinary serving path needs no capture buffers, snapshot clones or
per-mutation networking outside an attempt. The first integration gate is
shadow-only comparison against a still-serving A. A complete receiver alone
does not qualify a source for cutover.

## Data frames

Use postcard 1 with the serde field and variant order in the Rust
definitions. Use fixed-width logical integer types, ordered collections,
explicit presence and raw byte strings. A host framing layer must
authenticate and bind the offer, transfer and message kind. Bound encoded
frame size, expanded size, row counts, individual lengths, retained log
bytes, shadow memory, lag and seal time before allocating. Reject trailing
bytes, invalid variants and unsupported records. Split large values into
immutable referenced chunks verified before use. An indivisible batch
above the negotiated limit aborts capture. Never truncate a transaction.
Do not emit prompt, tenant, credential or physical descriptor content
into logs.

| Message | Semantics |
| --- | --- |
| HELLO / ACCEPT | Exchange offers and limits, bind participants and transfer. No authority change. |
| BASE(section, part, last, rows) | Immutable state at S. Start each section at part zero. Process carried sections in ascending manifest order. Close even an empty section with an explicit final part. |
| BATCH(position, changes) | Exactly one atomic, nonempty transaction. Start at S+1. Only live sections. One transaction can change several tables. |
| ACK / GAP | Report independent received and applied positions, plus next base section/part. Ask for the missing contiguous range. Never skip a gap. |
| QUIESCE / LANE_READY | Collect old command acceptance and input report cuts. Hold later reports at the participant. |
| SEAL(through, state_root, lanes) / PREPARED | Require F equal to the contiguous applied position and validate the complete manifest, state root, references and expected lane set. F may equal S. |
| COMMIT / ACTIVATE / ACTIVE | Persist a unique decision, issue the higher-term grant, obtain matching participant receipts. Only the confirmed routes are eligible. |
| ABORT / RESUMED | Before commit, persist an abort, reconcile retained reports to A and explicitly release all prepared holds. |

BASE, BATCH and SEAL are the current typed `Body` variants. The other
messages describe host responsibilities. Every control exchange echoes
the session identity and operation key. Identical retries return the
recorded response. A different body for an existing key is a conflict.
The transport spools early batches while BASE is incomplete. It validates
duplicate bytes and re-ACKs identical replays without calling the receiver
again. The receiver rejects duplicates or gaps without advancing. A
missing retained range requires a new S and attempt. If B crashes, resume
only from a verified durable shadow and its matching cursors. Otherwise
start over before commit.

## Consistency and ordering

### Current capture mechanism

The serving host takes complete logical cuts. Multiple local writes inside
one interval are folded into the resulting transaction. It does not run
a second scheduler or replay Link traffic. During initial copy, the
directory duplicates large indexed slabs in bounded slices, tracking
writes and repairing touched rows before S. The frozen image is encoded
by the controller thread. At S, the host starts cumulative directory
tracking and the usage journal. The base includes the configuration,
cache and usage baselines. The receiver installs these on the isolated
target before acknowledging the first checkpoint. Later positions carry
the current cumulative changes relative to S, plus current images of the
other owners. Only changed blocks travel. The final verified cache
and usage changes apply once to the corresponding installed bases.
A component that exceeds its tracking or memory budget invalidates the
attempt. The current host starts a new attempt on a failed connection.

For each original control session the migration-specific lane uses one
ordered barrier. Its accepted command and applied report positions are
both one after the matching Seal and Sealed messages. Transport FIFO
orders earlier work. Worker Active and CaughtUp and each original gateway
cancellation marker must reach B before scheduling resumes. Use a fresh
lane for the next attempt.

**S.** At an owner-thread boundary, install the mutation recorder and
pin the corresponding base as one operation. Capture configuration mailbox
work, incoming requests and replies, local lifecycle changes, timer decisions,
scheduler results, attempted sends, rollbacks and asynchronous completions.
For separate owners take a barrier with an explicit per-owner input position.
Pin immutable chunks or copy on first subsequent write, including deletions
and recycling. Serialize and transmit off the scheduling thread. A live
iterator over a changing directory cannot define S.

**S+1 through F.** Log the committed outcome of each atomic transition,
including its side-effect obligations. Preserve observer-visible order
even within a router turn. An external send must have a stable operation
identity and recorded intent before it can escape. A late result is a
new transition. Use a single sequence of batches, with a contiguous
prefix of successful applications. A can append locally and replicate
asynchronously while it remains authoritative. Do not wait for B on
each request. If local recording cannot keep up, invalidate migration
and continue serving on A.

`Shadow::stage` imports one base part. Validate uniqueness, canonical
keys and required objects. Resolve forward references in a second pass
after all sections close. `Shadow::apply` stages all changes, validates
the resulting graph and publishes the entire batch or none. On error,
retain the previous image and position. Never execute scheduling,
timeouts, hooks, billing callbacks, DMA, sends or client replies during
replay. Derived state may rebuild in parallel if invisible until verified.
No live table may independently jump to a more recent position.

**F.** Gate new ingress with a bounded queue and existing deadlines.
Stop initiating external work. Freeze each old command lane after its last
issued ID. Require durable acceptance or explicit non-acceptance for every
command through the cut. A participant buffers subsequent reports, including
cancels, under their original IDs. A applies every report through the agreed
per-lane prefix and records the residual outbox. Wait for or explicitly bridge
pending RPC responders. No participant may silently lose a report in either
direction. Freeze A's remaining writes and timers and record F.

`LaneCut` identifies a logical participant, incarnation and lane. Its two
positions are inclusive contiguous high-water marks. Sparse acceptance
requires reconciliation before sealing. Reject missing, extra, duplicated
or stale lanes. A send acknowledgment is distinct from execution completion.
B keeps an accepted command outstanding until its semantic receipt arrives.
A proven unsent action may be delivered once after commit using the same
logical identity. Any ambiguous result requires participant reconciliation.

## Commit, clocks and recovery

The host must verify the same canonical state root at F, the exact expected
participants and all profile invariants. `Receiver::into_prepared` returns
only a candidate. Persist one decision for the tuple of cluster, attempt,
owner, term, epochs, profile, offer digest, S, F, state root and lane cut.
A linearizable compare-and-swap on the old owner and term may establish B
as the only new writer. A planned two-party implementation may instead use
an irrevocable durable release to a single successor if all restarts enforce
it. Never authorize takeover by timeout. Persist enough state to recover
the prepared image before releasing A, or remain unavailable on its loss.

B must rebind passive sessions and accept all post-cut reports exactly once
before using the affected capacity. A receipt from a previous term is
allowed only through a validated successor lane for an inherited outstanding
operation with its original subject and generation. It cannot confer new
authority. Never reuse a slot, token or lease on the strength of an epoch
change. A stale issuer, process restart or late old-session disconnect
cannot revoke a newer binding.

Encode time as integer offsets from an agreed source monotonic reference
at S, carrying an elapsed sample at F and a measured uncertainty budget
for activation. Preserve spent queue time, TTLs and relative order. Rebase
once at activation, including the pause. Expire client deadlines conservatively
and keep safety holds until positive proof. Reconcile heartbeats before
running liveness timers. A shadow never fires timers.

Before commitment the only recovery is an authenticated abort to A or a
reconciled retry. On ambiguous decision, hold new grants and query the
durable authority. After commitment A may drain old sockets and relay
responses. It cannot resume scheduling. To reverse, perform a new transfer
at a higher term. Source loss before preparation has no automatic takeover
guarantee.
