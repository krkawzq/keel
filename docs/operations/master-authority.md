# File-backed master authority

[`Authority`](../../crates/keel-migrate/src/authority.rs) records the single
writer decision for a [planned handoff](../protocols/master-migration.md).
The host authenticates both peers, validates the complete model offer,
freezes the source and checks participant receipts. The file stores the
decision and verification evidence. The host must preserve the prepared
image independently or stay unavailable if it loses that image.

## Storage contract

Provision a durable, empty, private directory dedicated to one cluster.
Pass the same directory and nonzero cluster ID to `Authority::new` on both
masters and on every restart. Require coherent cross-host reads, exclusive
file locks across all participants, atomic create and replacement by rename,
hard links, and durable file and directory sync. Verify those guarantees on
the actual mount before enabling handoff. Local locks on separate hosts,
eventually consistent storage and automatic failover on loss of a lock do
not meet this contract. Keep the directory mounted and its path stable.

Only trusted controllers may write this directory. Never replace, edit,
expire or roll back its files. Do not substitute a fresh directory if a
mount or file goes missing. The lock and decision files must be regular
files in this directory.
Bootstrap refuses to re-create a missing lock in a nonempty directory.
Each operation locks the stable `lock` inode using an exclusive Linux
open file description (OFD) lock across the entire file. The
[lock adapter](../../crates/keel-file-lock/src/lib.rs) uses
`F_OFD_SETLK`. Both masters must support it on the shared mount. Do not
substitute `flock` or a process-scoped record lock. Some shared filesystems
honor `flock` only within one host. A process-scoped lock can disappear
when the same process closes an unrelated descriptor for the inode.

Authority format 2 requires OFD locking. A version 1 directory cannot be
adopted in place. Keep existing authority files intact for reconciliation.
Never mix implementations using different lock families. Before creating a
pending intent A holds the lock across a challenge to B. B must observe
contention on a separately opened descriptor. An unexpected acquisition
rejects the handoff before admission or membership changes. The probe
supplements the subsequent checks of the same durable record on both hosts.
The writer syncs `next`, renames it over `authority` and syncs the directory.
Readers also sync the directory before returning a decision so a crash
immediately after rename can be reconciled. Each versioned postcard record
has a SHA-256 checksum and an 8 MiB payload limit. The checksum detects
corruption. It provides no authentication.

Before a new attempt replaces a terminal decision, the writer retains the
decision as `decision-<32 hexadecimal digits>` keyed by attempt ID. Reserve
space for one such record per past attempt, the current record and one
temporary write. Only the current record may authorize a transition.

## Transition order

1. Give each process a fresh, nonzero epoch. Only the initial source calls
   `bootstrap(epoch)` on a new cluster. This creates term 1. A retry requires
   the identical epoch and `Initial` state. A restarted process cannot inherit
   a grant by copying the previous epoch.
2. Serialize handoffs at the current owner. Call `begin(transfer, &offer)`
   before participant holds. It compares cluster, owner and term, rejects a
   reused attempt ID, and persists `Pending` with the transfer and the digest
   of the complete postcard offer. Use canonical binding bytes on both sides.
3. Freeze at F and validate the shadow and exact lane cut. Call
   `prepare(transfer, &seal)` to persist `Prepared`. Keep both routers frozen.
4. Call `commit(transfer, &seal)` on the source. The exact prepared decision
   changes the owner to the target and advances the term once. The target
   checks `verify_commit(transfer, &offer, &seal)` using its own verified
   image before activating participants. Schedule only after reconciling
   the buffered reports and confirming the routes.
5. To cancel before commitment, persist `abort(transfer)`. Only a matching
   `Aborted` decision allows the original owner to reconcile the participants
   and reopen its lanes at the original term. After commitment the old owner
   stays fenced. A reverse handoff requires a new attempt and higher term.

## Cut budget

The serving controller uses `Authority::until(deadline)` for the final
readback and commit. This handle retries a contended lock until its deadline
and checks time again before renaming the decision. `Error::Deadline`
reports expiry before publication by this call. Retry a timed-out abort
from the original handle with a fresh deadline. Aborting the identical
attempt is idempotent. If a concurrent commit wins, an abort conflicts and
the caller must reconcile the committed decision. Chaining `until` calls
only shortens the existing deadline. A deadline cannot interrupt a system
call. After rename, preserve the ordinary uncertain-publication rules.

## Lost replies and failures

On error, keep any frozen writers fenced. In particular, `Error::Uncertain`
can mean that publication succeeded. Retry the identical operation while
its decision is current or call `read()` under the same lock. Verify the
exact transfer and evidence before acting. A pending or prepared record
cannot reopen a stopped source. A stale decision cannot activate a target.
A missing, unreadable or corrupt record, an incomplete bootstrap or missing
prepared image requires keeping the cluster unavailable until the state is
reconciled. A timeout never grants ownership.

## Exercise a shared mount

Use a new disposable, private test directory on the intended filesystem,
separate from every live authority. Run the following release test on two
hosts with the same absolute `KEEL_AUTH_TEST_DIR`. Set `KEEL_AUTH_TEST_ROLE`
to `source` on the first and `target` on the second. Build the test binary
before starting both sides so compilation does not consume a peer timeout.

```sh
cargo test --release --locked -p keel-migrate --test shared_authority --no-run
cargo test --release --locked -p keel-migrate --test shared_authority -- --ignored --nocapture
```

The test requires mutual exclusion, reacquisition after release and
agreement on one durable decision in each of 100 commit/abort races.
It leaves the test directory for inspection. Use a fresh one for each run.
This check cannot establish durability under a filesystem or power failure.
