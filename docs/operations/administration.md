# Manage a running cluster

Use the master administration port. Set `--master-http` to override the local
default. Commands below use the [managed example](../getting-started/distributed-serving.md).

```sh
./target/debug/keel-deepseek-v41-serve admin --master-http http://127.0.0.1:19080 status
./target/debug/keel-deepseek-v41-serve admin node node-a
```

Read the latest snapshot before and after an operation. A command can return
success when the router accepts it, before the node has finished applying it.

## Change runtime settings

Use [runtime configuration](runtime-configuration.md) to tune a live
master and its managed workers. Validate the change against the current
revision and check node acknowledgments after applying it.

## Pause and resume a node

A cordon blocks new placement immediately. A pause waits for work to
finish and keeps the workload and its resources registered. Use
`--scope compute` to keep serving cache reads or `--scope all` when the
maintenance requires an idle data path.

1. Check that the remaining nodes cover the model, service tiers and
   required capabilities. Record the master `epoch`, node `incarnation`
   and `assignment_generation` from `admin status`.
2. Optionally run `admin cordon node-a` before waiting for a pause. Inspect
   `admin dependencies node-a` to find the work still using the node.
3. Run the pause. Include the recorded identity when an operation must
   apply only to the original workload.
4. After maintenance, resume the same instance. Check `admin health node-a`
   and replica readiness before relying on restored capacity.

```sh
bin=./target/debug/keel-deepseek-v41-serve
"$bin" admin pause node-a --scope all --timeout 5m --on-timeout abort --wait
"$bin" admin node node-a
"$bin" admin resume node-a --wait
"$bin" admin health node-a
```

## Move cache and drain a node

Preview the selected scope and inspect the projected capacity before
starting a transfer. A preview makes no reservations. A separate
`migrate-kv` operation can copy cache to a destination, move entries or
evacuate a selected range. A planned drain can run evacuation itself.

```sh
"$bin" admin migrate-kv node-a --target node-b --mode copy --max-tier gpu --preview
"$bin" admin drain node-a --target workload-stopped --cache evacuate --preview
"$bin" admin drain node-a --target workload-stopped --cache evacuate \
    --timeout 5m --on-timeout keep-waiting --wait
"$bin" admin start-workload node-a --wait
```

`workload-stopped` releases the assignment and leaves the agent in standby.
Use `restart-workload` to combine stop and start. To remove a machine, use
`shutdown` and verify agent exit. `--requests cancel` can interrupt streams
immediately. `--on-timeout force` allows forced completion at the deadline.
`--cache discard` permits losing local cache. Review
[resource release conditions](../architecture/fault-tolerance.md) before
using these options. The [CLI reference](../reference/cli.md#cluster-administration)
lists tier, destination, concurrency and bandwidth controls.

## Inspect operations and failures

Without `--wait`, record the returned `id` and `epoch`. Poll an individual
operation or watch changes in its phase, active request count, migration
progress and blocking details. Supply the epoch again when acting on the
operation. Numeric IDs can recur after a master restart.

```sh
"$bin" admin operations
"$bin" admin operation "$id" --expected-epoch "$epoch" --watch
"$bin" admin migrations
"$bin" admin retired-nodes
"$bin" admin events --epoch "$epoch" --after "$sequence" --follow
```

Use `admin cancel-operation "$id" --expected-epoch "$epoch" --wait` while
the operation still allows cancellation. Already submitted transfers
remain subject to completion and fencing. `retired-nodes` reports pending
I/O even when the old instance no longer contributes capacity.

For event monitoring, start with the `epoch` and `sequence` in the cluster
snapshot. When that cursor expires, `events --follow` emits a record with
a `snapshot` field and continues from the new snapshot's cursor. A gap can
occur in the event history. Refresh derived state from the snapshot.

## Administration during a planned master handoff

The [master migration profile](../protocols/deepseek-v41-migration.md)
requires a stable membership and replica layout. Finish node operations,
explicit KV migrations, role changes, extent publication and replica
recovery first. Wait for pending loans and all elastic moves, including
parked requests, to settle. The router also rejects private or leased
native routes, outstanding permits and connector transfers. An unbound
admission or lifecycle policy, custom cache migration policy or cluster
planner blocks handoff.

During the hold, new administrative changes and joins are rejected. Health
checks and mandatory agent shutdown still run. Ordinary managed inference
and its KV traffic can continue. A settled loan keeps its operation ID,
donor incarnation, base role, tier, generation and age. Recall it on the
successor with the original loan ID.

The successor retains completed operations with their original epochs.
An identical retry with the same retained `request_id` returns the recorded
result, including when it carries the original `expected_epoch`. A new
command must use the current epoch if it supplies that condition. The
successor starts a new event stream. Its event pages include a
`predecessor` object with the former master's `epoch` and last `sequence`.
A cursor from the previous epoch requires a new snapshot. The successor
does not redeliver past events to local observers.

## Change one replica

Find `replica_id` and `role_generation` under the target node. Use these values
together. If a command encounters a stale generation, read the snapshot again
and reassess the change.

- `admin resource <replica> <generation> --lock` locks both automatic role
  (P/D) and Decode tier changes; use `--lock-role` or `--lock-tier` to lock one
  dimension. `--prefill`, `--decode`, and `--prefill-pages` set limits as a
  complete replacement. Unspecified dimensions revert to physical limits. Zero
  pauses new admissions in that dimension. Use `--clear-limits` to remove the
  override.
- `admin role <replica> <generation> decode <tier>` requests a role change.
  A P/D transition drains the replica first. A hot change can activate a
  [negotiated profile](../protocols/control-plane.md) in the same process.
  A Decode tier change can proceed with active sequences.
  `--restart` requests replacement of the local engine and requires restart
  support. Inspect `pending_role`, `restart_pending`, health, and the new
  generation before treating capacity as available.
- A manual role change locks the replica. Use `admin resource` with `--unlock`
  and its current generation to allow automated transitions again.
  The QoS planner checks manual role changes against the donor tier minimum,
  minimum Prefill count and last Vision producer. Pending and unavailable
  replicas cannot satisfy these floors.
- To keep a converted decoder in its new tier as its base, wait for the
  acknowledged generation. Then use
  `admin resource <replica> <generation> --adopt-current --lock-role --unlock-tier`.
  This permits in-place tier changes while keeping the replica in Decode.
  Use `--lock-tier` or `--unlock-role` for the other directions.
  `--no-preemptible` prevents new automatic loans while still permitting
  returns to the base placement; `--preemptible` permits automatic loans again.
  Check the [resource fields](../reference/admin-api.md#replica-operations)
  before making additional changes.

## Restart with prefix history

Use a snapshot to retain logical cache credit while restarting with cold
physical pools. The serving binary supports this in `master` and `all-in-one`
modes (as well as a library-embedded router launched via `Serving::standalone`).
Each router owns its own history. Use separate files for independent routers
and a directory with restricted permissions.

1. Configure the exporting process before the maintenance window. In a
   master file the following example keeps history even while reporting
   physical hits. For the `all-in-one` `--qos-config` flag, put `physical` at
   the file root, then use `[billing]` and `[billing.snapshot]`.

   ```toml
   [router.qos]
   physical = "shared"

   [router.qos.billing]
   basis = "physical"
   accept_body_salt = true
   unsalted = "partition"
   block_tokens = 64
   tier_domains = { interactive = "interactive", batch = "batch" }

   [router.qos.billing.snapshot]
   save = "/srv/keel/history.bin"
   ```

   This example assumes trusted identity injection. Keep your existing
   partition and physical isolation rules. To select a subset, add
   `domains = ["interactive"]` under the snapshot table. A selection omits the
   unnamed default domain. Use a separate destination for a filtered export.

2. Stop new traffic and drain gateways. Send SIGTERM or SIGINT to the
   serving process that owns the router. Keep nodes available while it
   drains. Wait for a successful exit and the saved record and page counts.
   The drain timeout covers request completion. Allow additional time for
   file I/O. A crash, forced kill or expired drain deadline does not publish
   a successful maintenance snapshot.

3. On restart, keep the model ID, logical block size, physical namespace
   policy and relevant domain names. Set `basis = "history"` under the billing
   table and set `load = "/srv/keel/history.bin"` in the snapshot table.
   Leave `save` configured to refresh the file on the next clean shutdown.
   Check the loaded counts before resuming traffic. A new physical page
   layout does not require importing old KV. The
   [accounting formulas](../concepts/prefix-caching.md#physical-isolation-and-logical-accounting)
   do not change the physical work charged by the scheduler.

The [file writer](../../crates/keel-accounting/src/snapshot.rs)
streams a single binary format to a private file alongside the destination,
syncs it, renames it atomically and syncs the directory. It includes a SHA-256
checksum, model and domain identities, partition digests, prefix keys, access
times and recency order. Protect this metadata as private. The checksum
detects corruption and does not authenticate the writer.

An explicit load fails startup on a missing file, invalid contents, an
incompatible identity, a future timestamp or an index exceeding the global
[limits](../reference/configuration.md#cache-accounting). Keep host
clocks synchronized. Downtime counts toward freshness and retention. Restore
discards expired records and reapplies per-scope budgets. Clearing `load`
starts a cold history. Preserve the source file separately when diagnosing
a rejected snapshot. When changing per-domain limits, provision enough
records, blocks and active bytes to decode the selected data first. The
router settles deferred capacity work before saving, then restores each
domain using its own retention window. Inspect the [per-domain restore
statistics](../reference/metrics.md#history) after startup.
