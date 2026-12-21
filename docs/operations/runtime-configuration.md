# Tune a running master

The [service launcher](../../crates/keel-serving/src/serving/live.rs)
accepts versioned changes on the managed master's trusted admin listener.
Use matching builds on the master and managed nodes. The WebUI and inference
listeners do not expose this API. Standalone gateways and library-embedded
routers (`Serving::standalone`) have their own configuration.

CPU affinity is fixed at startup. Runtime reads omit `affinity` and writes
to it return HTTP 400.

The [constraint compiler pool](../reference/configuration.md#constraint-compiler-pool)
uses local startup settings. Runtime reads report the router's admission policy
in `scope.requires_compiled_constraints` and the embedded pool's configured
process count in `scope.embedded_compiler_workers` (zero without a local pool).
The count excludes remote workers and does not measure health. Commands stay
private and runtime edits to compiler settings return HTTP 400.

Deployment-specific `model` keys in this view come from the
[assignment allowlist](../development/adding-a-model.md#3-assemble-a-serving-path).
Use the plan endpoint to inspect the next assignment. A live `generation`
change applies to new requests once their preprocessing worker receives it.

## Read, validate and apply

Use the [managed CPU example](../getting-started/distributed-serving.md).
Read the configuration before writing. The following commands assume a
fresh process at revision 0. Substitute the revision returned by your master.

```sh
bin=./target/debug/keel-deepseek-v41-serve
"$bin" admin runtime
cat >changes.json <<'JSON'
{
  "router": {"min_gather_tokens": 256, "queue_timeout_secs": 90},
  "gateway": {"admission": {"http": {"max_requests": 256}}},
  "node": {"stream_min_tokens": 2, "stream_flush_ms": 5},
  "node_overrides": {"node-a": {"batch": {"prefill_chunk": 1024}}}
}
JSON
"$bin" admin runtime validate 0 changes.json
"$bin" admin runtime apply 0 changes.json
"$bin" admin runtime nodes
```

The file contains only the changes. The CLI wraps it with the expected
revision. For the same operation over HTTP, send a JSON object such as
`{"expected_revision":0,"changes":{"router":{"queue_timeout_secs":90}}}`.
Use named fields for object settings. Positional arrays cannot replace
objects. The HTTP concurrency watermark must stay positive.

| Method and path | CLI after `admin runtime` | Effect |
| --- | --- | --- |
| GET `/admin/v1/runtime` | No arguments | Read the current revision, editable configuration, scope and rollback availability |
| POST `/admin/v1/runtime/validate` | `validate REV FILE` | Compile and validate a candidate and list changed fields without publishing it |
| PATCH `/admin/v1/runtime` | `apply REV FILE` | Commit one candidate on the router owner loop |
| GET `/admin/v1/runtime/nodes` | `nodes` | Check the targeted registration and last acknowledgment on each healthy replica node |
| POST `/admin/v1/runtime/plan` | `plan REV NODE_ID` | Send `expected_revision` and numeric `node_id` to preview the target `assignment` and the associated `peers` array of node IDs and assignments. A multi-node preview needs a complete set of available members. The preview reserves no resources |
| POST `/admin/v1/runtime/rollback` | `rollback REV` | Exchange the current and previous settings using a new revision |
| POST `/admin/v1/runtime/reset` | `reset REV` | Restore the startup settings using a new revision |

For rollback and reset send only `expected_revision`. Writes merge objects
recursively. Arrays replace the entire list, including QoS groups. Use
`null` to clear optional fields or remove a named entry under `roles.nodes`,
`node_overrides`, `tiers`, `domains` or `tier_domains`. When editing a group,
start from the current groups array to retain the other entries and their
settings. A node override is a partial object layered on top of `node`.
Remove the whole override to inherit all global fields again.

Validation and no-op writes keep the revision unchanged. A successful change
returns `applied`, `revision`, `changed` and `replica_updates_queued`.
Unknown fields, invalid limits and immutable settings fail with HTTP 400.
The read-only [change journal](../reference/admin-api.md#request-evidence-and-reports)
records previous and new revisions. Selected numeric and boolean settings
such as `router.min_gather_tokens` also emit before and after values.
`redacted_count` includes all other changed paths. Dynamic keys, arbitrary
model options and nested arrays stay out of the audit log.
A stale revision or incompatible live state returns 409. Re-read after 409
or 503 before retrying. A cold start begins at revision zero.
The API keeps one previous configuration in memory and never edits TOML.
Record durable defaults in the deployment configuration separately.

### Planned master migration

The [master migration protocol](../protocols/master-migration.md) treats
runtime configuration as fixed during a transfer. Finish writes and check
node acknowledgments before capture. A fresh target imports the source
revision, current settings, startup settings and optional previous settings.
After handoff, `reset` restores the source startup values and `rollback`
selects the last published values before the current revision. Both preserve
the target's local bindings, gateway ID, paths and other startup-only fields.
Check the revision on the active master before submitting a new change.

The [settings codec](../../crates/keel-serving/src/serving/live/migration.rs)
uses postcard fields in order `version: u8 = 1`, `revision: u64`,
`current: bytes`, `startup: bytes`, `previous: Option<bytes>`. Each view is
compact UTF-8 JSON with sorted object keys and a 4 MiB limit. All views must
validate against the target deployment and reproduce the original bytes.
Import installs the effective policy before router state. The router restores
worker tuning targets and acknowledgments separately. Import issues no new
worker updates or admin revisions. Discard the private target on failure.

### Update preemption order

Use the patch-only field `router.qos.preempt_orders` to replace one or more
tiers' [donor lists](../components/qos.md#select-donors) at the current
revision. For example, a cluster with `interactive` and `batch` tiers can
validate and apply this changes file using the commands above.

```json
{
  "router": {
    "qos": {
      "preempt_orders": {"interactive": ["node-a:d1", "batch"]},
      "rebalance": {"tier_sustain_ms": 300, "tier_cooldown_ms": 1500}
    }
  }
}
```

The master rejects unknown target tiers and patches that also set `groups`.
Read the resulting `groups[].borrowing.preempt_order` in the runtime view.
An empty list restores default selection. Policy replacement preserves
issued moves and their cooldowns. The new order applies to future decisions.
Existing loans follow the configured return conditions.

## Scope and timing

The GET response is the editable view of the running deployment. Durations
with an explicit suffix use that unit. HTTP read, write, idle and shutdown
timeouts use JSON objects with `secs` and `nanos`. For other field meanings,
see [the configuration reference](../reference/configuration.md).

| Section | When changes take effect |
| --- | --- |
| `router` | The next scheduling turns use updated queue and pin limits, queue timeouts, short-prefix locality preferences, frontier restore thresholds, handoff lead, placement costs and balancing. Shorter timeouts may immediately expire waiting work. |
| `router.reclaim_max_idle_secs` | Set a positive integer in seconds to start idle measurement for [early discard](../design/kv-eviction-policy.md). Changing the limit preserves elapsed time. Set `"disabled"` to resume ordinary chained reclaim. Zero is invalid. Issued transfers remain intact. |
| `router.qos` | The router rebuilds policy and queue quotas. Existing leases, manual resource overrides and physical cache remain. The scheduler retains weighted service accounting when group identities and units match. Toggling `router.qos.prefill_share_barrier` enables or disables cross-tier Prefill share barriers globally without draining active requests and pushes the updated worker setting to replica nodes. |
| `router.qos.billing` | New transactions use the selected basis, partition behavior and pending budget. Limits and TTLs update in place. Maintenance reclaims over-budget history incrementally. Existing transactions retain their basis and pending charges. |
| `polling` | `tick_ms` controls the fallback router tick. `budget` controls incoming, outbound, decode candidates and prefill admissions per turn. |
| `management` | [Node management](../reference/configuration.md#node-management) controls future joins, startup deadlines, recovery, migration, drain defaults and event capacity. Shortening heartbeat timeouts can immediately mark silent nodes down. Setting a required label to null removes it. |
| `cluster.drain_timeout_secs` | The master caps its own shutdown wait at 30 seconds. |
| `http`, `gateway_timeouts` | Embedded gateway connection caps, per-request HTTP limits and timeouts, CORS origin, router and preprocessing deadlines and worker cache TTL. HTTP requests retain their policy from the start of header reading. |
| `gateway.default_tier` | Embedded gateway fallback tier, readiness probe and future assignments. Explicit tier headers take precedence. |
| `gateway.admission` | HTTP uploads at the embedded gateway, preprocessing and media reservations on participating workers. Existing permits remain charged even when ceilings shrink. `media.max_bytes` is bounded by each stash. |
| `input`, `generation` | New preprocessing requests use the context cap, extra stop IDs and deployment-specific generation defaults. The deployment and model context caps remain upper bounds. A request keeps its renderer and limits through tokenization. |
| `gateway.chunk_cache`, `gateway.chunk_fetch_timeout_ms`, `gateway.media_*` | Worker sync intervals, gather, staging, journal and spill limits, future fetch deadlines and media input limits. New requests use the updated [URL fallback](../concepts/multimodal-processing.md#unavailable-image-urls) setting. Existing transfers keep their deadlines. Deferred image decode uses the current byte and pixel limits, including for staged images. Fetch timeout cannot exceed half the arena quarantine. `media_buffer_bytes` affects new assignments only. |
| `node`, `node_overrides`, `router.prefill` | Sent to replica nodes. Check acknowledgments. Batch settings affect subsequent scheduling, stream settings affect new streams, and recovery settings affect later recovery attempts. Progress and load timeouts may affect active work. A replacement replica inherits the last accepted settings and its assembly policy. Clearing an override restores the defaults of the active role. A hot restart retaining the policy also retains its base defaults. A role change or cold rebuild uses the newly installed policy's defaults. |
| `roles`, `model`, `gateway.preprocess_ep` | Future assignment templates. Editing them does not evict active replicas or replace a running engine. Inspect `runtime plan` and use the separate [node lifecycle API](../reference/admin-api.md#node-operations) when a new assignment is appropriate. |

Model adapters can expose default reasoning effort levels and token budgets for
chat, thinking and maximum-effort modes, the output ceiling, the stop string
limit, thinking-sampling enforcement, and tool declaration budgets under
`generation.schema_limits` (`max_tools` in `1..=1024`, default `512`;
`max_declaration_bytes` in `1..=4194304`, default `2097152`;
`max_declaration_nodes` in `1..=131072`, default `65536`). Model-specific keys
come from the deployment.

[Node settings](../../crates/keel-router/src/runtime_tuning.rs) cover heartbeat
and RPC intervals, pending output bytes and frames, stream buffering and
retries, prefill, decode, auxiliary and load deadlines, recovery attempts
and backoff, and Vision wait and target settings. Under `node.batch`,
`prefill_chunk` and `max_batch_members` change optional batch limits (pass
`null` to clear them). `disable_mixed` and `disable_lookahead` are booleans
that can turn off prepared behavior; set them to `false` to restore the launch
policy (`null` is rejected for these boolean fields). The engine retains its
original prepared modes and speculation schedule.

## Confirm delivery and recover

Master acceptance and node delivery are separate. The master validates and
publishes one revision, then sends the latest desired settings to healthy
replica nodes, including their colocated preprocessing workers. Inspect
`admin runtime nodes` for `startup`, `pending`, `applied` or `rejected`.
Each target carries its own revision. A master-only change leaves that target
revision unchanged. During propagation, different workers can use different
revisions. The [control protocol](../protocols/control-plane.md#online-tuning)
describes retries and registration checks.

A rejected node keeps its previous settings. Inspect `rejection` and node
logs, then submit a corrected change or roll back. Check pending nodes for
connectivity and build compatibility. A rollback restores settings only.
It cannot recover evicted cache records, expired requests or completed
operations. Avoid changing deadlines during an outage without inspecting
current work.

Changing the ordered QoS tier list requires empty request queues and no active
requests. Registered replicas require stable group IDs, so only append tiers
while replicas remain registered. Rollback and reset obey the same checks.
Billing domain changes require drained history transactions. Only empty
domains may be removed. Existing indexes survive additions.
The block size, snapshot paths, physical namespace,
model identity, checkpoint, page layout, socket bindings, worker pool sizes
and allocated arena sizes stay fixed for this process. The API never
rebuilds a workload automatically.
