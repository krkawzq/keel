# Logical prefix history

[`keel-accounting`](../../crates/keel-accounting/src/lib.rs) stores application-defined
chains of complete page keys. A [scoped prefix index](pages.md#scoped-prefix-index)
stores each contiguous range's timestamp in an `Inline<u64>` column.
History updates and expiry affect only this independent tree. Physical
cache eviction leaves the history intact. An application chooses page size,
key derivation, identity, when to publish and how to report the result. The
store has no dependency on a serving process or device topology.

## Direct use

`HistoryStore<P, C>` accepts any partition key implementing `Copy + Eq + Hash`.
Use `()` for a single partition. Declare independent named domains in
`HistoryConfig.domains`. Each domain has its own index and limits. Passing
`None` selects the default domain. An unknown name returns `UnknownDomain`.

```rust
use keel_accounting::{HistoryConfig, HistoryStore, PageKey};

let mut config = HistoryConfig::default();
config.domains.insert("documents".into(), Default::default());
let mut store = HistoryStore::<u32>::new(config).unwrap();
let keys = [PageKey(11), PageKey(22)];
let domain = Some("documents");
assert_eq!(store.observe(domain, 7, &keys).unwrap(), (0, true));
assert_eq!(store.lookup(domain, 7, &keys).unwrap(), 2);
assert_eq!(store.lookup(domain, 8, &keys).unwrap(), 0);
```

The example uses synthetic keys. Real keys must identify the entire path to
each page, including the seed. `lookup` counts fresh pages without touching
recency. `observe` reads the prior hit and refreshes the path in one traversal.
`publish` writes directly. `extend` requires the base path to still exist,
then refreshes it and appends the new pages. An empty extension does nothing.
Writes report whether admission succeeded. Eviction can follow immediately.

Run `maintain` periodically to expire retained records and settle reclamation
debt. Freshness controls lookup. Retention controls when maintenance drops
old records. Both use the same clock. `SystemClock` anchors monotonic elapsed
time at startup. For deterministic replay, pass a nondecreasing millisecond
clock or a closure to `HistoryStore::with_clock`.

`HistoryLimits` covers the store and per-partition defaults. `DomainLimits`
overrides retention, per-domain ceilings and local partition limits. Aggregate
usage is tracked incrementally. A sorted set contains the oldest timestamp
per nonempty domain. The per-pass reclamation budget counts records.
`trim` applies an explicit size and age cutoff to one partition in one
domain. `trim_all` applies the same partition limits independently across
all domains and returns total removals.

## Optional transactions

[`HistorySession<I, P, C>`](../../crates/keel-accounting/src/session.rs) owns a
store and a table of outstanding operations. Pick a unique live ID of type
`I: Copy + Eq + Hash`. The application decides when each event occurs.

1. `stage` retains a chain. Identical tips within a domain share a buffer.
   The byte budget charges each retained vector once. A duplicate ID keeps
   the existing operation. A read-only stage captures a prior hit under
   pressure and releases the incoming keys.
2. `observe` reads the prior page count and optional continuation key.
   Before commit, repeated observations can see intervening writes.
3. `commit` publishes once. With a zero extension allowance the operation
   ends here. A read-only operation never publishes.
4. `finish` can publish a bounded continuation after commit. `cancel` releases
   pending state. A committed prefix survives cancellation. Use `drained`
   for exclusive store access once all operations are complete.

## Snapshots

[`write_snapshot` and `read_snapshot`](../../crates/keel-accounting/src/snapshot.rs)
work with arbitrary finite Rust streams. Only persistence requires
`SnapshotKey`. Built-in codecs cover unsigned integers through 128 bits,
fixed byte arrays, unit and optional keys. A custom codec must supply a
distinct stable tag and self-delimiting encoding. Set `key_namespace` to
identify the application's key derivation and page units. Use compatible
clock epochs across exports and restores.

An export drains outstanding reclamation debt and includes all domains by
default. An explicit selection includes just the named domains. Restore
requires an empty store. The reader checks the namespace, codec, domain
names, timestamps, capacity limits and SHA-256 digest before installing
any index. The digest detects accidental corruption. Use trusted inputs.

`save_file` publishes via a private temporary file, file sync, rename and
directory sync. `load_file` accepts a regular file. See the [shared billing
policy](../../crates/keel-billing/src/lib.rs) for an example of
translating observations into [response usage](../concepts/prefix-caching.md#physical-isolation-and-logical-accounting).

## Billing policy

`keel-billing` implements the router's `UsagePolicy` over the history store.
Pass a stable namespace to `Billing::open(namespace, model_id, physical, config)`,
`identity(namespace, request)` and `prepare_keys(namespace, job, hint)`.
The shared launcher uses `Profile::NAMESPACE`. Keep it stable across aliases,
workers and restarts. Changing it changes salt and prefix hashes, and makes
existing snapshots incompatible.

## Live master migration

The [migration protocol](../protocols/master-migration.md) transfers the
router's dispatch facts, selected observation and commit flag together with
the corresponding policy image. A custom `UsagePolicy` must implement both
`migration_export` and `migration_import`. Their defaults reject transfer.
Call them at the same ownership boundary as the router ledger. Pass the
source monotonic base instant S to each export and its local equivalent to
each import, including time spent transferring and pausing before activation.

[Billing](../../crates/keel-billing/src/migration.rs) binds the model,
key namespace, effective rules, domain mapping and limits. Snapshot
paths remain local. Standalone export uses billing format 1, including the
full [history session](../../crates/keel-accounting/src/session/migration.rs).
During a transfer the router uses two components in the same authenticated
attempt. Both contain private partition keys.

1. Before S, call `migration_precopy` between scheduling turns until it
   reports completion. The billing adapter copies prefix records, segment
   metadata and key blocks in slices. At S, `migration_freeze` repairs
   writes and appends, captures open transactions and starts the journal.
   Run the returned encoder on the controller thread to produce the fixed
   format-1 `usage_base`. Policies using the default implementation still
   run `migration_begin` at S. On the target, install
   configuration first and call `migration_stage` to restore this base
   into a private session before pausing admission. The base stays fixed.
   The model protocol authenticates its contents and binds it to the tail.
2. At each capture, `migration_export` emits `usage_policy` in billing
   format 2. Both billing formats include sorted request overrides and a
   SHA-256 checksum. The format-2 history section carries all current
   counters, debt, transactions and the cumulative per-domain tree edits
   since the base. Each log records accepted key assignments with their
   original timestamps and actual local or global tail removals in order.
   Replay does not run admission, timers or reclamation policy.
3. At the seal, `migration_import` consumes the staged base once, applies
   only the final cumulative tail, checks the resulting counts and charges,
   and rebases the clock to the local equivalent of S. The restored clock
   must be at least as recent as every base timestamp and the last
   replayed assignment before any fresh write. This also applies when
   the log is empty. Each domain's replay begins at the common base floor.
   This keeps recency order monotone across successive transfers even when
   the checkpoint arrived late. Discard a failed shadow. Call
   `migration_release` on abort or retirement to free capture buffers.
   A policy without incremental support can use the default empty
   base and supply its full image at each cut.

The encoded tree logs share a 64 MiB budget divided equally across domains.
If a domain exhausts its share, export fails while local billing continues.
Budget separately for the pending chains and overrides at every cut. A live
capture excludes retuning and maintenance snapshot restore. Allow space
for a second copy of the prefix slabs and the serialized base. The source
owner still repairs dirty rows and sorts and encodes pending transactions
at the cut. Abort or retirement must release tracking even if a slice fails.

The session carries all domain trees in recency order, including retained
expired entries, signed millisecond offsets from S, clock phase, trim and
eviction counters, deferred reclaim work and the maintenance cursor. It
preserves staged observations, read-only prior hits, committed continuations,
shared chain users and their original byte charges. A limit reduction can
leave the live state temporarily above budget. Import checks the actual
charges and references without reclaiming, publishing or firing timers.
With a byte ceiling, a different reconstructed index charge rejects transfer.

Import builds a separate session and replaces the passive policy only after
validation. A failed import leaves the policy unchanged. Resume maintenance
and dispatch only on the activated owner. A blocked send can observe a fresh
prior hit. An accepted send reuses its committed observation across retries.
Only the owner finishing a request may release its chain or append output.

### Measure history transfer on a Linux CPU host

Run the [scale test](../../crates/keel-accounting/tests/migration_scale.rs)
first with 23,500 records, then with 2,350,000 records and 218,000,000
logical pages on a host with at least 32 GiB available.

```sh
cargo test --release --locked -p keel-accounting --test migration_scale -- --ignored --nocapture
KEEL_HISTORY_SCALE=full cargo test --release --locked -p keel-accounting --test migration_scale -- --ignored --nocapture
```

Both sizes use 17 synthetic partitions, disjoint chains of 92 or 93 pages
and 500 pending observations. The test cancels one observation and commits
one old prefix. It compares the changed 64 KiB blocks and the length row
for a full rewrite and a cumulative tail. It checks byte-for-byte agreement
after base restore and after tail replay. RSS and peak RSS cover the whole
test process, including two indexes and verification buffers. Times and
byte counts cover history only. They exclude the billing wrapper, network,
model framing, authentication and other master state.
