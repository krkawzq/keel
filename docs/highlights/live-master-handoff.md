# Zero-Downtime Live Master Handoff

Upgrading or migrating the control plane of a disaggregated LLM cluster is
notoriously harder than restarting a stateless API server. A live Keel master
simultaneously owns:

- a multi-gigabyte KV page directory tracking millions of physical slots,
  leases, pins, frontiers, and in-flight RDMA I/O fences,
- a multi-million-record prefix usage and billing history with pending
  transactions and deferred reclamation debt,
- active scheduling queues, QoS ledgers, early P→D bindings, and vision
  reservations,
- live client HTTP/SSE response streams whose Decode workers push tokens
  directly to the original gateway, and
- GPU workers holding resident model weights, CUDA Graphs, and terabytes of KV
  cache that must stay untouched.

Restarting the master in conventional serving stacks either tears down the GPU
fleet (destroying resident KV and paying minutes of weight reload and graph
capture) or aborts in-flight generations and risks split-brain DMA or double
billing.

Keel separates **router scheduling**, **gateway HTTP/SSE delivery**, and
**colocated worker execution** into independent lifetimes and transfers a
running cluster from master `A` to master `B` **in place** without restarting
GPU workers, reloading weights, invalidating physical KV, or dropping active
SSE streams—while enforcing strict single-writer safety (there may be a brief
pause with no writer, never two writers, and never a timeout-based takeover).

```text
Old master A (term t)                       New master B (term t+1)
  ├─ 1. Shared OFD lock probe + exact profile binding check
  ├─ 2. Prebind passive keel-link sessions from every live worker ──▶ B
  ├─ 3. Sliced 4 MiB precopy + base cut S (off-loop encoding) ──────▶ B stages base
  ├─ 4. Iterative 64 KiB block-diffed deltas (<= 8 rounds) ─────────▶ B patches shadow
  ├─ 5. Cut F: pause ingress, seal worker FIFOs, final Merkle seal ─▶ B validates graph & persists Prepared
  ├─ 6. Durable Authority::commit (term t → t+1, owner A → B) ──────▶ B verifies commit independently
  ├─ 7. Activate workers on B's FIFO; redirect A's gateway cancels ─▶ B replays reports, activates Serving
  └─ 8. Drain original SSE streams locally; forward new HTTP ───────▶ B handles all new traffic
```

## 1. Shared-FS cross-host OFD fenced authority (`keel-migrate` + `keel-file-lock`)

File-backed single-writer coordination on shared storage fails subtly under
conventional POSIX primitives: `flock` is host-local on several shared
filesystems, while POSIX `fcntl(F_SETLK)` record locks are process-scoped and
vanish silently whenever any unrelated file descriptor for the same inode is
closed.

Keel isolates lock semantics in [`keel-file-lock`](../../crates/keel-file-lock/src/lib.rs)
using Linux whole-file open file description locks (`F_OFD_SETLK`), and layers
the durable authority state machine on top in
[`Authority`](../../crates/keel-migrate/src/authority.rs):

- **Single stable `lock` inode + crash-safe publication**: Every transition
  acquires an exclusive OFD lock on `<dir>/lock`, writes a versioned,
  SHA-256-checksummed postcard record (`KEELAUTH\x02`, 8 MiB cap) to `next`,
  calls `fsync`, atomically renames `next` over `authority`, and `fsync`s the
  directory. Readers also `fsync` the directory under the same lock before
  returning a decision so a crash between rename and directory sync is always
  reconciled.
- **Active cross-host exclusion probe**: Before recording intent, `A` acquires
  `Authority::try_probe()` and sends `ControlMessage::CheckLock` to `B`. `B`
  must observe lock contention on its own separately opened descriptor and
  reply `LockContended`; if `B` acquires the lock, the mount lacks shared
  exclusion and the handoff aborts before touching membership or admission.
- **Monotonic terms, immutable history & restart fencing**: Transitions follow
  `Initial → Pending → Prepared → Committed` (advancing `term` by 1 and
  replacing `owner_epoch`) or `Aborted` (preserving `term`). Before a new
  attempt overwrites a terminal decision, the writer archives the previous
  record as a hard link `decision-<attempt>` so attempt IDs can never be
  recycled. `bootstrap(epoch)` refuses to reinitialize a nonempty directory or
  recreate a missing `lock` file, and `Error::Uncertain` keeps both writers
  fenced until reconciled via `read()` / `verify_commit()`.

## 2. Authenticated TCP migration transport with receipt recovery

State transfer runs on a dedicated host thread (`master-handoff`) over
[`Channel`](../../crates/keel-migrate/src/transport.rs) and
[`Records`](../../crates/keel-migrate/src/transport/records.rs)
(`keel-migrate/tcp/1`):

- **Transcript-bound AEAD framing**: Both peers authenticate with a private
  32-byte key (`KEEL_HANDOFF_KEY_FILE`, mode `0600`) and nonzero 128-bit
  cluster ID (`KEEL_HANDOFF_CLUSTER`). Each socket exchanges 32-byte random
  challenges, hashes `MAGIC || binding || client_chal || server_chal`, and
  derives directional `ChaCha20-Poly1305` keys via HKDF-SHA256 with monotonic
  64-bit record nonces and 1-byte record-kind AAD (`Hello`, `Header`, `Chunk`,
  `Ack`).
- **Bounded chunking & phase deadlines**: Payloads stream in 256 KiB encrypted
  chunks (default 64 MiB cap) with a whole-message SHA-256 verified before the
  receiver emits `Ack`. `Channel::limit_until` enforces a shared wall-clock cap
  across syscalls and reconnects, while `Cancellation` provides a shutdown-only
  socket interrupt handle for clean supervisor teardown.
- **Exact-cursor reconnect recovery (`Resume`)**: A transient socket error
  drops the wire without discarding volatile channel cursors. `reconnect` /
  `reaccept` bind fresh directional keys to the original transcript digest and
  exchange the last received 48-byte `Header`, classifying any in-flight send
  as `Resume::Continue`, `Resume::Resend` (enforcing identical length and
  digest), or `Resume::Delivered` (peer already acknowledged). Transport
  receipt never implies application or authority commit.

## 3. Pre-copy, cumulative slab/delta streaming & compact block encoding

Serializing a live KV directory or accounting history synchronously on the
router event loop would stall scheduling for seconds. Keel keeps hot-path
stalls bounded through cooperative pre-copy, compact wire encodings, and
cumulative deltas:

- **Cooperative 4 MiB sliced pre-copy**:
  [`CacheCopy::advance`](../../crates/keel-router/src/cache/precopy.rs) and
  [`DirectoryCopy`](../../crates/keel-pages/src/directory/migration/precopy.rs)
  duplicate directory slabs (`pages`, incarnations, `members`, `spill`, `nodes`,
  and touched `objects.entries`) in **4 MiB** slices per owner turn—omitting
  derived child hash maps on `Node` (which rebuild on import)—while
  [`HistorySession::precopy`](../../crates/keel-accounting/src/session/migration.rs)
  slices the accounting prefix index in parallel. Dirty slab tracking repairs
  every intervening write at the base cut `S`, after which frozen images are
  encoded off the router loop by the `master-handoff` thread.
- **Compact directory image (`KLPAGES\x04`) & cumulative deltas (`KLPDIFF\x02`)**:
  - [`pages::Blocks`](../../crates/keel-pages/src/directory/migration/pages.rs)
    packs 512-page blocks (`BLOCK = 512`, `SCRATCH = 64 KiB`) with linear run
    compression: sequential pages along a segment share predictable `prev`,
    `link`, `depth`, `copies`, and `incarnation` increments, emitting only
    16-byte `PageKey`s after the run header.
  - [`slots::Blocks`](../../crates/keel-pages/src/directory/migration/slots.rs)
    transmits only the touched `slots.fresh` prefix of live regions in
    4,096-slot blocks using stride-compressed `Run { first, len, stride ∈ {-1, 0, 1} }`,
    allowing untouched tails to map demand-zero on import.
  - After `S`, [`Directory::migration_delta`](../../crates/keel-pages/src/directory/migration/delta.rs)
    (`KLPDIFF\x02`) and
    [`HistorySession::write_migration_tail`](../../crates/keel-accounting/src/session/migration.rs) /
    [`Billing`](../../crates/keel-billing/src/migration.rs) export cumulative
    dirty rows and prefix journals relative to `S`, applied once onto the
    isolated base already staged on `B`.
- **64 KiB block-diffed wire protocol & incremental Merkle root**:
  The model adapter
  ([`crates/keel-models/src/deepseek_v41/migration/host.rs`](../../crates/keel-models/src/deepseek_v41/migration/host.rs)
  and [`tree.rs`](../../crates/keel-models/src/deepseek_v41/migration/tree.rs))
  carries 13 component owners across the 19 `MasterV2` tables in 64 KiB blocks
  (fragmenting batches above 1,022 rows into `< 64 MiB` packets). Only changed
  blocks travel per round, and a 16-level per-table sparse SHA-256 Merkle tree
  (`65,536` leaves per table) updates only dirty buckets so the canonical
  `state_root` is ready at `F` without rescanning unchanged state.
- **Exact deployment binding**:
  [`binding.rs`](../../crates/keel-models/src/deepseek_v41/migration/binding.rs)
  fingerprints checkpoint `config.json` and `.safetensors` shards (up to 6
  parallel reader threads), tokenizer assets, cache/frontier layout, job codec,
  billing rules, worker control contracts (`http-forward/v1`,
  `authority-ofd/v1`), policies, and row schemas before accepting a target.

## 4. Bounded owner-thread cuts & cross-component ownership verification

[`crates/keel-serving/src/serving/handoff.rs`](../../crates/keel-serving/src/serving/handoff.rs)
runs up to `MAX_ROUNDS = 8` iterative copy rounds while `A` keeps serving,
requiring a subsequent round to converge to `<= 8 MiB` in under one-third of
the `CUT_BUDGET` (`2 s`) before freezing ingress. Every capture and restore
call executes at a complete owner-thread turn boundary via
[`RouterEndpoint`](../../crates/keel-router/src/router/migration.rs)—never
serializing a live Rust object graph from another thread.

Before `B` persists `Prepared`, it runs a full read-only ownership audit in
[`Router::validate_migrated_graph`](../../crates/keel-router/src/router/migrate_check.rs)
alongside `catch_unwind`-isolated index rebuilds in `Directory`:

- Every queued Prefill/Decode job, vision placement, active
  `Prefill`/`Generation`/`Cancelling` request, retiring decoder, I/O fence,
  and deferred lease hold is reconciled against live directory leases, loads,
  queue pins, staging grants, and accounting entries—enforcing exact 1:1
  conservation (`owners.leases.len() == cache.live_lease_count()`, zero orphan
  pins or accounts).
- Every replica's router-owned counters (`active_seqs`, `reserved_seqs`,
  `reserved_kv_tokens`, `prefill_work.len()`) must exactly match the sum of
  restored allocations, and broken leases without a live replica are accepted
  only when fenced behind a `NodeLifecycle::Failed` workspace.

## 5. Session-bound worker rebinding over live `keel-link` sessions

Throughout handoff, managed GPU workers keep executing batches and serving RDMA
transfers without tearing down processes, KV arenas, or CUDA Graphs.
[`migrate_peers.rs`](../../crates/keel-router/src/router/migrate_peers.rs) and
[`crates/keel-node/src/handoff.rs`](../../crates/keel-node/src/handoff.rs)
coordinate a session-bound four-phase transition keyed by
`(cluster, attempt, source_epoch, target_epoch, term, node_id, incarnation, assignment_generation)`:

1. **Prepare & Passive Bind**: `A` sends `Action::Prepare` carrying `B`'s Link
   address. Each worker dials `B`, sends `BIND` on the new session, waits for
   `BOUND`, and returns `Phase::Prepared` to `A`. Replacing a passive session
   mid-handoff invalidates the attempt.
2. **Seal**: At cut `F`, `A` halts new dispatch and sends `Action::Seal`. Each
   worker stops issuing new router RPCs, waits for prior RPCs and outbound
   reports to settle so `Phase::Sealed` cannot overtake earlier messages on the
   FIFO, pauses chunk-migration control, and buffers subsequent reports.
3. **Commit & Activate**: Only after `Authority::commit` succeeds, `A` drives
   `Action::Activate` in progress-preserving 250 ms slices (`REPLAY_SLICE`).
   Each worker emits `Phase::Active` at the head of `B`'s FIFO before releasing
   any buffered report, atomically switches `*router` and `*session` to `B`,
   inserts `A`'s address into `fenced` so delayed old-term commands are
   rejected, updates its registration session probe, undials `A` (keeping any
   established gateway stream session open), and flushes buffered reports
   followed by `Phase::CaughtUp`.
4. **Abort (pre-commit only)**: Any failure before commit persists `Aborted`,
   drives `Action::Abort` (`Phase::Resumed`), undials `B`, and resumes `A` with
   zero worker disruption.

## 6. Gateway admission gating, SSE drain & HTTP forwarding

Because Decode nodes stream response frames directly to the gateway that
admitted each request, `A`'s HTTP and `ResponseStreamMux` plane stays alive
through drain while [`GatewayHandoff`](../../crates/keel-gateway/src/ingress/handoff.rs)
and [`http/forward.rs`](../../crates/keel-gateway/src/http/forward.rs) bridge
control and ingress cleanly:

- **Bounded pause & cancellation ordering**: At cut `F`, `A` flips `/ready` to
  `503`, pauses new local admission (`Serving → Paused`), parks arriving HTTP
  requests in a bounded FIFO waiter queue (`http_route`, capped at
  `max_concurrent_requests` with a 30 s wait timeout and live client disconnect
  detection), pins `B`'s Link session (`prepare_redirect`), and holds client
  cancellations in `Gate::held` so no cancel races the router mailbox drain.
- **Control redirect & FIFO cancel barrier**: After commit, `A` moves existing
  requests to `Phase::Draining(router, session)`, replays every held
  cancellation to `B`, and emits `GATEWAY_CAUGHT_UP` behind them—guaranteeing
  `B` sees every held cancel before resuming scheduling.
- **Transparent request-boundary HTTP forwarding**: Once `B` reports `/ready == 200`
  (or sends `ControlMessage::Active`), `A` calls `forward_to(http)` and wakes
  all queued HTTP connections. [`http/forward.rs`](../../crates/keel-gateway/src/http/forward.rs)
  relays queued and subsequent requests full-duplex to `B` at HTTP request
  boundaries (retaining buffered upload admission permits until bytes leave
  memory, normalizing `Content-Length`, and allowing a 250 ms response drain on
  upload FIN). Meanwhile, `A`'s original SSE streams finish directly to their
  clients. Once `GatewayHandoff::drained()` confirms zero active streams,
  pending RPCs, held cancels, and zero `normal_queued` Link bytes, `A` closes
  its Link lane to `B` so `B` is unblocked for future handoffs.

## 7. Epoch-gated activation & zero-stall warmup

Hashing a multi-hundred-gigabyte checkpoint on `B` can take seconds to tens of
seconds. To keep that I/O completely off the cutover window, operators can
launch `B` with `KEEL_HANDOFF_START_FILE`:

1. `B` starts in `Standby`, computes its full deployment binding in parallel,
   and publishes `handoff_waiting: true` alongside its fresh `master_epoch` at
   `GET /admin/v1/runtime` without contacting `A`.
2. When ready to cut over, the operator atomically writes `B`'s exact decimal
   `master_epoch` to `KEEL_HANDOFF_START_FILE` (absent or stale epochs are
   ignored; the file only triggers negotiation and never grants authority).
3. After `Authority::commit`, `B` independently confirms ownership via
   `verify_commit`, replays all worker `Active → reports → CaughtUp` and
   gateway `GATEWAY_CAUGHT_UP` barriers, activates its disjoint gateway ID
   range (`Standby → Serving`), and opens scheduling only after every route
   probe succeeds.

## Related code & documentation

- [Planned master handoff design](../design/master-handoff.md) · [Master migration protocol](../protocols/master-migration.md)
- [Migration transport over TCP](../protocols/migration-transport.md) · [DeepSeek V4.1 migration profile](../protocols/deepseek-v41-migration.md)
- [Operating a master handoff](../operations/master-handoff.md) · [File-backed master authority](../operations/master-authority.md) · [Gateway handoff](../operations/gateway-handoff.md)
- [`crates/keel-migrate/`](../../crates/keel-migrate/src/lib.rs) · [`crates/keel-file-lock/`](../../crates/keel-file-lock/src/lib.rs) · [`crates/keel-pages/src/directory/migration/`](../../crates/keel-pages/src/directory/migration.rs) · [`crates/keel-serving/src/serving/handoff.rs`](../../crates/keel-serving/src/serving/handoff.rs)
