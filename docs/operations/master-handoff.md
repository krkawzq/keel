# Planned master migration

Keel can transfer a running managed cluster between two compatible serving
processes. This path is **experimental and opt-in**. It leaves weights and
physical KV on surviving workers. The original gateway queues arrivals during
the cut and forwards to the ready successor. The host leaves the predecessor
process running for the upstream switch. This does not move the listening
IP, replace worker binaries, provision machines or elect after a crash.
See [gateway handoff](gateway-handoff.md) for HTTP and drain semantics.

Read the [ownership rules](master-authority.md),
[transport contract](../protocols/migration-transport.md) and
[gateway constraints](gateway-handoff.md) before enabling either endpoint.
The controller starts on the dedicated master process. A model must
implement the [host profile](../../crates/keel-migrate/src/host.rs).
The bundled [DeepSeek profile](../protocols/deepseek-v41-migration.md)
checks immutable identity and the complete offer before admission.

## Preconditions

* Use a source already started with migration enabled. Both peers require
  authority format 2, OFD lock support and the shared exclusion probe. The target is a
  new, empty master. Both use the same logical cluster, exact migration
  profile, effective model and compatible worker protocol. Check actual
  compiled features and engine capabilities. An old binary without the
  handoff protocol needs a bootstrap deployment.
* Use unique Link process names, distinct advertised addresses and
  non-overlapping ranges starting at each gateway ID for all HTTP workers.
  Use independent log and diagnostic files. Provision CPU and RAM on B.
  Both require a dedicated router loop and remote preprocessing. Disable
  external hooks for this path. Keep ordinary Link and admin listeners on
  a trusted network. The migration socket has separate authentication.
* Keep only managed workers and embedded gateways. Finish unsupported
  native work, remote gateway sessions, role changes, drains, moves,
  remaps and configuration fanout. A departing colocated inference
  worker must retire independently of its master process. Check the
  remaining capacity and physical retirement before migrating.
* Use the same private, durable [authority directory](master-authority.md)
  with coherent cross-host locking. It must exist and be empty for the
  initial source. Keep keys, logs and config files outside it. Every
  restart must use the same authority. A new epoch cannot bootstrap over
  an existing decision. Never bypass a refused start by dropping the
  environment or replacing the directory.

## Launch parameters

Set these variables on the **master processes only**. Without either
address variable normal serving does not start the controller.

| Variable | Scope and value |
| --- | --- |
| `KEEL_HANDOFF_CLUSTER` | Both. Stable nonzero decimal u128 identifying the logical cluster. |
| `KEEL_HANDOFF_DIR` | Both. Path to the same cluster-specific authority directory. |
| `KEEL_HANDOFF_KEY_FILE` | Both. Private regular file with 32 random binary bytes shared by the two peers. No group or other permission bits. |
| `KEEL_HANDOFF_LISTEN` | A. Socket address for the migration listener. B may set its own distinct listener for a subsequent handoff. |
| `KEEL_HANDOFF_SOURCE` | B. Reachable migration socket address on A. By default transfer starts when the local profile is ready. |
| `KEEL_HANDOFF_START_FILE` | Optional on B. Wait for an operator-owned file containing B's decimal master epoch before contacting A. |

After provisioning the shared variables, the following commands illustrate
two independent application processes with already prepared configuration
files. Replace the example addresses with the appropriate internal IPs.

```sh
KEEL_HANDOFF_LISTEN=192.0.2.10:19170 "$OLD_BIN" master --config "$SOURCE_CONFIG"
```

Start the target on the second host when A is serving and the workers are
ready. The DeepSeek adapter hashes up to six separate checkpoint files
concurrently, preserving file identities in name order. Keep the checkpoint
immutable and leave A serving during this I/O.

```sh
KEEL_HANDOFF_SOURCE=192.0.2.10:19170 KEEL_HANDOFF_LISTEN=192.0.2.11:19170 \
  "$NEW_BIN" master --config "$TARGET_CONFIG"
```

To separate checkpoint verification from the admission pause, set
`KEEL_HANDOFF_START_FILE` to a dedicated path before launching B.
Wait until B reports `handoff_waiting` as true at `GET /admin/v1/runtime`.
Read its `master_epoch` string and atomically publish that value as a small
regular file at the chosen path. Keep the parent directory private to the
operator. The controller ignores absent or stale values. The gate initiates
normal negotiation. It grants no serving authority.

## Cutover and retirement

1. Verify the original epoch, worker incarnations, assignments, roles,
   queues, transfer obligations, runtime revision and tier-specific health.
   Check that A can carry the load while B prepares.
2. A checks that B sees the lock it holds before recording intent.
   B remains passive during installation. A freezes incompatible mutations
   and sends the base and successive changed component blocks. Watch
   `[handoff] copy round` for position, bytes, capture and elapsed time.
   The controller requires a small tail within its round budget.
3. A queues new HTTP arrivals, waits for pre-submit work and seals the
   worker FIFOs. Existing Decode output still goes to A. Do not retry
   an ambiguously accepted generation.
4. B validates the final state and persists preparation. A reads it from
   the shared store and conditionally commits. B verifies the decision
   independently. Wait for `[handoff] activated` and successful route
   probes for every tier before forwarding new requests to B. The logged
   pause is measured inside A. It excludes target startup, external
   routing propagation and application-level warmup.
5. Verify `handoff_forwarding` on A. Switch the upstream endpoint to B
   and wait for `[handoff] original streams drained`. Verify terminal
   accounting and outstanding proxy connections before signaling A
   through its application supervisor. A continues forwarding until then. Update
   future worker launch configuration, ingress and monitoring to B.
   The protocol changes running agents' routes in memory only. Keep
   infrastructure and unrelated colocated processes intact. Roll worker
   binaries separately using [node administration](administration.md).

## Limits and failure handling

The initial channel handshake and source hello have two-second timeouts.
Worker binding uses a separate 15-second barrier. Large state messages
allow 300 seconds each during copy. Joining the controller interrupts
outstanding socket I/O on its current connection. Administrative writes
and controller operations use independent mailboxes. Each gets one turn
before scheduling resumes. A queued command that expires before its
owner claims it cannot run later. A running command must finish before
the controller can interpret its result.

Large directory slabs are copied before S in slices of up to 4 MiB of
row storage per owner call. The built-in billing policy also copies its
[history index](../components/accounting.md) in slices. Changes are
repaired at S, then a dedicated thread encodes both frozen copies. B installs the baseline before final
sealing. The controller samples cumulative directory edits, accounting
changes and the other owners between scheduling turns. It ships changed
64 KiB blocks. Budget for a second copy of resident metadata. Repairs, pending
transactions, active grants, queues, validation and final replay still
cost router time even with a small network delta. The host allows eight
rounds including the base, requires a subsequent round of at most 8 MiB
in under one third of the two-second precommit budget. The budget starts
when A begins queuing arrivals. It covers the ingress barrier, worker seal,
last transfer, preparation and the start of authority publication. If it
expires before publication, A aborts and reconciles workers before releasing
the queue locally. While waiting for an abort or commit decision, lock
contention is retried with fresh two-second deadlines. Worker rollback
and activation preserve progress across 250 ms slices. The controller reports delayed
activation after two seconds and every 15 seconds thereafter. No timer
grants dispatch or rolls back a committed decision. A deadline cannot
interrupt an in-progress filesystem call or CPU operation. A stalled shared store can delay safe recovery.
The image bound applies to all components together.
Provision additional memory for staging, live memory, reconstruction and
hash trees. A single application process does not exercise cross-host
bandwidth, filesystems, registration costs or actual GPU work.

Before production use, replay the deployed page count, region capacity,
history size and number of active and queued requests with a release
build. Measure router capture stalls separately from transfer time and
the final pause. Do not infer production latency from process count alone.
A controller deadline bounds channel waits, not an arbitrary CPU call
or blocking filesystem operation.

Before commitment a failed attempt must persist an abort and reconcile
worker reports before A resumes. If preparation fails, inspect the
authority decision, both controller logs and per-worker state. A new
attempt needs a fresh target. During an ambiguous decision keep both
sides fenced. After commitment only B may schedule. A must remain alive
to deliver worker activation and finish old streams. Losing A before
activation or losing B's prepared memory can require operational recovery.
The decision record is not a durable copy of the migration image.
There is no automatic crash failover or guaranteed zero admission gap.
