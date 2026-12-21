# Serving configuration

The managed launcher reads a separate TOML file for each process. The
[configuration types and validators](../../crates/keel-serving/src/config.rs)
define the common schema. A deployment profile supplies the model, role and
hardware options described here. These fields live under `backend` in Rust.
Their TOML and node assignment JSON keys remain at the same level as the
common fields. Use the [sample master](../getting-started/master.toml) and
[sample node](../getting-started/node.toml) together.

Sizes of type `ByteSize` accept integer bytes or strings such as `"512MiB"`.
K, M, G, and T use powers of 1,024 with or without `B` or `iB`. Plain integer
fields such as `max_prefill_queue_bytes` take an integer. Time suffixes denote
milliseconds (`_ms`), microseconds (`_us`), or seconds (`_secs`).

The [runtime interface](../operations/runtime-configuration.md) exposes
the editable subset and additional controls for active nodes and workers.
Online edits last for the current master process.

## Constraint compiler pool

Enable [constraint compilation](../components/constraints.md) in preprocessing
by placing a top-level `[constraint_pool]` table in each process that hosts
a worker. This includes an embedded master gateway, a standalone gateway
with `gateway.with_preprocess = true`, and each managed node assigned
preprocessing. On a managed node the pool starts with the assignment.
An absent table leaves local pool compilation disabled.

Here is an example for a DeepSeek V4.1 adapter. Supply paths on the worker
and use the same compiler, tokenizer and program format as its engines.

```toml
[constraint_pool]
command = [
  "/path/to/vllm/.venv/bin/python", "-m",
  "vllm.keel.models.deepseek_v41.precompile",
  "--model", "/models/deepseek-v41", "--ready"
]
workers = 2
timeout_ms = 10000
startup_ms = 90000
cache_bytes = 2147483648
retention_ms = 600000
process_bytes = 0
```

| Key | Default | Purpose |
| --- | --- | --- |
| `command` | required | Literal argument vector including the executable and any readiness flag, executed without a shell |
| `workers` | 2 | Compiler processes per preprocessing worker, 1 through 64. Active helpers borrow compute permits from the [worker pool](../components/constraints.md#compile-on-a-preprocessing-worker). |
| `queue_depth` | 16 | Distinct waiting keys per pool, 0 through 64. Zero requests immediate load shedding whenever all helpers are busy. |
| `timeout_ms` | 10000 | Compilation deadline, 1 through 600000 ms. Leave headroom in the gateway preprocessing timeout for tokenization, publishing and transport |
| `startup_ms` | 90000 | Readiness deadline, 1 through 600000 ms. Include warmup in the managed workload startup budget |
| `cache_bytes` | 2147483648 | Local program publication capacity in bytes |
| `retention_ms` | 600000 | Program retention window, 1 through 86400000 ms. Cover router queueing, handoff and retries |
| `process_bytes` | 0 | Per-compiler address space ceiling in bytes. Zero leaves limits to the host and compiler |

Keep the executable and its options in trusted local configuration. The
assignment carries only `requires_pool` for this feature. A managed worker
that receives this requirement without a local compiler rejects the assignment
before loading the model. Configure a routable Fabric address for every worker,
including a fixed gateway with its tokenization cache disabled. Select the
[transport backend](../components/transport.md) independently of compiler limits.

All initial helpers share one readiness deadline. Failed initialization
cancels the whole pool without waiting for a blocked process launch or host
callback. Each supervisor retains its own permit and reaps any child when
the blocking operation returns. A published pool joins its supervisors
during shutdown.

A master with `[constraint_pool]` requires a compiled program reference on
every constrained submission. A master with exclusively remote workers can
enforce the same admission policy without a local command.

```toml
[cluster]
require_compiled_constraints = true

[gateway]
with_preprocess = false
```

The requirement applies to external gateways as well. Configure all workers
before enabling it. Keep gateway, router, nodes and engine builds compatible.
The [runtime view](../operations/runtime-configuration.md) reports the policy
and embedded pool size. Changing either requires a new service process.

For direct launch, pass the first TOML table alone to
`all-in-one --constraint-pool-config FILE`. Embedders set
`StandaloneConfig.constraint_pool` on processes hosting workers and
`StandaloneConfig.require_compiled_constraints` on an independent router.
All-in-one enables the admission requirement automatically when it has a pool.

## Master

### Cluster and gateway

| Key under `[cluster]` | Default | Purpose |
| --- | --- | --- |
| `proc_name`, `router_ep` | `master`, `router` | Process and endpoint identifiers |
| `link_listen`, `link_advertise` | `tcp:0.0.0.0:19000`, unset | Control listener and advertised route |
| `link_session_timeout_secs` | 15 | Positive idle timeout for a Link session, set at startup |
| `admin_bind`, `webui_bind` | `127.0.0.1:19080`, unset | Management and optional read-only UI |
| `worker_threads`, `drain_timeout_secs` | 4, 300 | Host workers and local shutdown interval |
| `transport_addr`, `enable_rdma`, `rdma_nics` | unset, false, empty | Transport control address and backend selection |
| `require_compiled_constraints` | false | Enforce the [compiler pool](#constraint-compiler-pool) policy even without a local pool |

| Key under `[gateway]` | Default | Purpose |
| --- | --- | --- |
| `enabled`, `bind` | true, `0.0.0.0:8080` | Embedded gateway and HTTP listener |
| `http_workers` | `(cpus / 2).clamp(2, 8)` | Embedded master gateway only, set at startup. Positive worker count; defaults to half the available CPU parallelism clamped to 2–8 (fallback 2). For N workers reserve gateway IDs `gateway_id` through `gateway_id + N - 1` inclusive, all within 0–65535 and distinct from external gateways. See [execution model](../architecture/execution-model.md#event-loops-and-cpu-work). |
| `gateway_id`, `default_tier` | 1, `default` | Unique gateway identity and fallback tier |
| `with_preprocess`, `preprocess_ep` | true, `preprocess` | Offer a local preprocessing worker |
| `stash_bytes`, `media_buffer_bytes` | 128 MiB, 16 MiB | Compressed media and media buffer budgets |
| `media_fetch_timeout_ms` | 15000 | Media retrieval timeout |
| `media_url_text_fallback` | false | Replace unavailable HTTP(S) image parts with [text links](../concepts/multimodal-processing.md#unavailable-image-urls) during preprocessing |
| `media_max_images`, `media_max_bytes` | unset | Optional model limit overrides |
| `chunk_cache_bytes`, `chunk_fetch_timeout_ms` | 256 MiB, 50 | Tokenization cache and remote lookup timeout |

`[gateway.chunk_cache]` controls synchronization, staging, outstanding bytes
per peer and in aggregate, gather limits, spill, and reporting. See
[tokenization](../concepts/tokenization.md).

### Node management

The master owns managed admission, recovery and operation defaults. The
[administration API](admin-api.md) accepts overrides for individual operations.

```toml
[management]
heartbeat_timeout_secs = 30
startup_timeout_secs = 1800
suspect_grace_secs = 0

[management.membership]
allow_dynamic_join = true
allow_rejoin = true
allow_live_replacement = false
required_labels = {}
standby = false

[management.recovery]
request_replacement = false
rebalance_on_loss = false
max_prefill_retries = 1

[management.drain]
timeout_secs = 300
request_policy = "finish"
cache_policy = "evacuate"
on_timeout = "keep-waiting"

[management.migration]
default_max_tier = "host_pool"
target_policy = "auto_fallback"
skip_shared_storage = true
max_in_flight_batches = 4
max_slots_per_batch = 64

[management.events]
capacity = 65536
```

- A zero heartbeat timeout disables the clock check. A positive
  `suspect_grace_secs` gives silent nodes a chance to send another heartbeat
  while admission is suspended. A lost Link session immediately retires the
  instance. The positive startup timeout applies from assignment to workload
  registration. Set it high enough to cover the model load.
- Membership rules apply to managed agents using `NODE_HELLO`. When dynamic
  joins are disabled, name every permitted agent under `[roles.nodes.NAME]`
  or as an [explicit execution group member](#explicit-execution-groups).
  Each `required_labels` entry must match the agent's advertised labels.
  With `standby`, agents wait for a start command before loading.
- A fresh incarnation from the same connected peer and endpoint can
  replace its own workload. A different owner retries until the current
  owner is gone unless live replacement is enabled. Maintenance always
  blocks a takeover. With rejoin disabled the master holds each name lost
  to failure until rejoin is enabled or the master exits.
- Recovery always retires the lost instance. `request_replacement` publishes
  a `CapacityRequested` event for external orchestration.
  `rebalance_on_loss` advances the next sampling time of an installed resource
  or role planner. The retry budget applies to eligible prefill attempts.
- Drain defaults choose `finish` or `cancel` for accepted requests,
  `evacuate` or `discard` for cache and `keep-waiting`, `abort` or `force`
  for the deadline. A paused workload can also retain its cache.
- Migration supports optional positive `max_in_flight_bytes`, `max_batch_bytes`
  and `bandwidth_bytes_per_sec`. Omit a byte limit to leave that dimension
  unrestricted. For a fixed destination tier set `target_policy` to
  `explicit:host_pool` or `explicit:storage:0`.
- The positive event capacity bounds in-memory history. A subscriber
  whose cursor expired fetches a fresh cluster snapshot before continuing.

The [policy interfaces](../../crates/keel-router/src/router/policies.rs)
receive borrowed state on the router loop. A deployment can install its
policies in `Deployment::management` at startup and on changes to management
settings or named membership. The optional cluster scheduler can submit one
workload-bound operation per sample. The router checks the instance and
assignment generation before accepting it. Use event subscribers for
network calls and external resource allocation.

### Cluster event hooks

Top-level `[[hooks]]` entries on the master can subscribe to journal events.
Master, node and gateway configurations also support local service hooks.
See [event and lifecycle hooks](hooks.md) for roles, modes, budgets and delivery limits.

### Model and routing

`[model]` sets `model_id`, `model_path`, `page_tokens`, `startup_timeout_secs`
(600), and optional `idle_gpu_utilization`. Both `mock` and `dry_run` default
to false. Choose at most one. The deployment supplies the default model name
and page size. A model adapter can add optional model-specific fields.
Page size and model startup timeout must be positive. Startup, drain,
queue and queue pin deadlines must fit the host monotonic clock.
Standalone launches accept 1 through 65,536 local ranks per role,
calculated as the product of TP and the replica count.

`idle_gpu_utilization` targets idle power as a fraction of the device power
limit. Use a finite number from 0 to 1. A node's `hardware` setting takes
precedence over the selected role template, which takes precedence over
`model`. An explicit zero disables the target at that level. An omitted field
inherits, and the root default is off. Direct launch (`all-in-one`) accepts
`--idle-gpu-utilization`. Ratios use double precision through launch.

The live settings view exposes the configured model and role values, including
`null` for unset fields. Patch a role value to `null` to inherit the model
value, or patch the model value to `null` to clear the cluster default.
Changes apply on the next assignment. A role restart with a target template
uses that template and the current model default, subject to the existing
node hardware override. Running engines keep their launch settings.

| Key under `[router]` | Default | Scope |
| --- | --- | --- |
| `max_prefill_queue_requests`, `max_prefill_queue_bytes` | 4096, 536870912 | Jobs awaiting admission |
| `queue_timeout_secs` | 120 | Stage deadline |
| `reclaim_interval_ms` | 50 | Cache reclamation interval |
| `reclaim_max_idle_secs` | `"disabled"` | Omit this field or set it to `"disabled"` to follow the configured pool chain. A positive integer such as `1800` enables [early discard](../design/kv-eviction-policy.md) after that many idle seconds, only under reclaim pressure. Zero is invalid. |
| `max_inflight_reclaim_moves_per_pool` | 4096 | Positive limit on outstanding [component copies](../architecture/kv-cache.md#write-back-pressure) per source pool across all kinds and triggers. Lowering it lets existing transfers finish. |
| `max_pinned_queue_pages`, `queue_pin_ttl_secs` | 16384, 10 | Temporary pins while queued |
| `min_gather_tokens`, `overlap_vision_gather` | 512, true | [Short-prefix locality preference](../components/router.md#prefix-selection) in tokens (0 disables the preference) and image overlap |
| `min_frontier_branch_tokens` | 512 | Minimum restored cursor (in tokens) required for host frontier or partial-page branch reuse (`0` disables); independent of `min_gather_tokens` |
| `handoff_select_lead_steps`, `handoff_transfer_lead_steps` | 2, 1 | Selection lead must be at least the transfer lead. See [adaptive leads](../architecture/disaggregated-serving.md#early-binding). |
| `reject_when_no_healthy_replicas` | true | Refuse an unavailable route subject to failover policy |
| `queue_during_decode_recovery` | false | With strict admission and a positive queue timeout, allow waiting for a compatible recovering decoder in the requested tier on a healthy active node. Normal queue bounds, cancellation and deadlines apply. These arrivals do not pin prefix pages. Quarantined or administratively drained replicas do not qualify. |
| `incremental_prefill_min_pages` | 512 | Minimum prompt page count before Prefill admission reserves only the first chunk and allocates remaining pages incrementally via `GROW_LEASE` (`0` disables). |
| `query_threads` | auto `(cpus / 8).clamp(2, 6)` | Total threads including `router-loop` for [read-only scheduling queries](../components/router.md#scheduling-queries). Values above 64 use 64 threads. Use `0` or `1` to run inline. |

- [`[router.prefill]`](#prefill-cost-policy) controls the shared cost window.
- `[router.cost]` controls [Prefill and gather costs](../components/qos.md#prefill-placement-costs)
  and [Decode costs](../components/qos.md#decode-placement-costs). Enable `[router.role_balance]`
  for [single-tier P/D balancing](../components/qos.md#choose-a-role-planner)
  only when no service groups are configured. Set `restart_on_switch = true`
  (default `false`) under `[router.role_balance]` to restart switched replicas
  with the target `[roles.prefill]` / `[roles.decode]` template while preserving
  Master-owned GPU KV pools (`preserve_kv_v1`). For lossless target-template
  P↔D restarts, configure matching KV pool geometry across roles (symmetric
  `available_kv_bytes`, `handoff_slots`, `page_tokens`, and `parallelism`, plus sufficient
  private VRAM headroom for the larger role's graph capture or vision
  encoder).
  A node override applies to both restart targets when it declares `both`.
  If it omits the role, the original assignment determines the applicable
  targets. The node validates handoff capacity after resolving the role and
  rejects changes to the retained handoff slot count. Some model adapters
  require at least one handoff slot even on decode because their workspace
  always includes a handoff kind.
- `[router.qos]` and `[[router.qos.groups]]` configure
  [service tiers](../operations/configuration.md). Do not combine configured
  groups with enabled `role_balance`. Declare the default and all decode tiers.

See [QoS policy composition](../components/qos.md) for the full table structure.
`router.qos.selection` controls request ranking and batch sizes. Use
`router.qos.rebalance` for replica movement. When multiple `[[router.qos.groups]]`
are configured, each group must declare a strictly distinct `priority`. Each group
has independent `queue`, `running`, `prefill`, `decode` (`preempt_batch`,
`queue_batch`, optional `return_batch` and
[`share_slots`](../concepts/quality-of-service.md#share-decode-slots)), and `borrowing` (`preempt_order`, `borrow_from`,
`min_replicas`, `return_below_percent`, `return_hold_ms`) tables.

With service groups, `router.qos` supports `max_gather_bytes_per_round`
(unlimited by default), `trace_every` (default zero), and
`prefill_share_barrier` (boolean, default `true`). Each group sets
`prefill.share` (positive integer, default 1). Setting
`prefill_share_barrier = false` disables inter-tier Prefill share ratios,
producer region partitioning, and worker per-group step partitioning globally
across all configured groups (all-on or all-off, tunable at runtime); `running`
and `queue` quotas and Decode tier policies remain active. The optional
`running` table sets [admission limits](../concepts/quality-of-service.md#control-prefill-admission).
Billing mappings must refer to declared tiers.

### Elastic Prefill and Decode loans

A managed master can opt into [elastic placement](../components/qos.md#elastic-loans)
for grouped QoS. Use the following block with existing `fast` and `standard` groups.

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
```

| Elastic field | Default | Meaning |
| --- | --- | --- |
| `enabled` | `false` | Requires in-process switching. Enabling it with `restart_on_pd_change` is invalid. |
| `mode` | `"observe"` | `"off"` uses the ordinary planner in pools without outstanding elastic obligations. `"observe"` projects P/D moves. `"enforce"` issues them. Effective mode is off unless all three enable gates above are open. |
| `idle_decode_order` | `[]` | Ordered slots for spare producers. Repeated tiers allocate distinct slots. |
| `protect_order` | `[]` | Unique donor tiers, most protected first. Both lists require declared tiers. Empty lists disable new loans in that direction. |
| `max_pause_ms` | 15000 | Movement watchdog in milliseconds, 1 through 30000. A shorter inherited deadline wins. |
| `max_parked_requests` | 32 | Concurrent staging reservations, 1 through 4096. Direct moves reserve fallback space too. |
| `max_parked_bytes` | 1073741824 | Host staging budget in bytes, 1 through 281474976710656. Allow 40 MiB of control, prompt and output space per moving request plus its fixed page grant. |
| `min_progress_between_moves` | 16 | Positive policy hint for discretionary moves. The built-in P/D role-change path, including loans, permits evacuation at the previous committed cursor. Loan residence and cooldown govern automatic role changes. |
| `max_decode_to_prefill` | 1 | Maximum concurrent D-to-P loans per pool. Zero prevents borrowing. |
| `min_prefill_backlog_ms` | 500 | Inclusive high watermark for [queued and parallelizable in-flight Prefill work](../design/elastic-prefill-decode.md#p-pressure-idle-slots-and-returns). Must fit in a 64-bit unsigned microsecond counter when enabled. |
| `idle_backlog_ms` | 50 | Inclusive low watermark for queued and **all** remaining Prefill work. Requires no eligible queued or excess work. Must be below the high watermark when enabled. |
| `idle_hold_ms` | 60000 | Continuous idle interval before returning or lending. |
| `min_loan_ms` | 120000 | Minimum ordinary residence after the target generation is acknowledged. |
| `return_cooldown_ms` | 180000 | Pool-wide delay after a return or recall before starting a new loan. |

Set `decode.pd_lend_below_batch` in each donating group to a positive integer
at most `decode.preempt_batch`. Omission prevents donation. For example, use
24 with a normal ceiling of 48. Set `borrowing.accept_idle_prefill = true`
(default false) in each receiving group. This is independent of
`allow_borrow`. The total `max_borrowed_replicas` still applies, including a
zero veto. The [runtime API](../operations/runtime-configuration.md) accepts
the same fields. Replace the complete groups array when editing group
options. An occupied or reserved slot must retain its tier at the same index,
including while disabled. Return or adopt outstanding loans before removing
their tiers. See [elastic loans](../components/qos.md#elastic-loans) for
disable and resume behavior.

### Prefill cost policy

The router and worker use the same [rolling cost window](../concepts/quality-of-service.md#rolling-cost-windows).
This table applies to grouped and ungrouped requests.

```toml
[router.prefill]
cost_exponent = 0.5
planning_horizon_steps = 4
min_chunk_tokens = 128
max_concurrent_prefills = 0
```

| Field | Default | Meaning |
| --- | --- | --- |
| `cost_exponent` | 0.5 | Exponent on remaining compute cost, finite and in [-1, 1] |
| `planning_horizon_steps` | 4 | Virtual service window of 1 to 64 steps |
| `min_chunk_tokens` | 0 | Minimum member size subject to remaining work and hard limits. Zero selects the page size |
| `max_concurrent_prefills` | 0 | Maximum prompt members in one physical launch. Zero uses the worker limit |

The horizon does not allocate future GPU tickets or additional KV slots.
Tune the unit cost separately in [the placement profile](../components/qos.md#prefill-placement-costs).

### Long prompts and queue capacity

At 64 tokens per page, 1,048,576 tokens occupy 16,384 pages. Reserve context
and workspace headroom for generated tokens as well. Check the maximum
prompt length, per-kind slot quotas and active prefill concurrency together.
Prefill admission reserves the prompt workspace up front. Keep capacity
for shorter jobs when setting tier limits.

The default queue pin budget covers one fully cached prompt of this size.
For a queue with up to 16 such cached prefixes, consider these settings
after accounting for the eviction pressure of longer-lived pins.

```toml
[router]
max_pinned_queue_pages = 262144
queue_pin_ttl_secs = 60
```

A larger budget protects cached prefixes while requests wait. It does not
create physical slots. Size the TTL against observed queue wait and leave
room for active leases and reclaim. Review tier pin ceilings and reserves
as well. The queue stage deadline remains `queue_timeout_secs` (120 by
default).

### Cache accounting

Set `[router.qos.billing]` in a master file or `[billing]` in the file
passed to `--qos-config`. This policy also works without service groups.
The independent `router.qos.physical` setting (`physical` at the root of
`--qos-config`) defaults to `request`. That mode keeps the preprocessed
tenant. The `shared` setting uses a common physical namespace even with
an explicit tenant header. The router enforces this setting with or
without an accounting policy.

The following example assumes a trusted ingress and shared physical KV.

```toml
[router.qos]
physical = "shared"

[router.qos.billing]
accept_body_salt = true
basis = "best_and_history"
unsalted = "partition"
ttl_seconds = 259200
retention_seconds = 604800
tier_domains = { interactive = "interactive", batch = "batch" }
```

| Key | Default | Meaning |
| --- | --- | --- |
| `basis` | `physical_and_history` | Select the [cached-token formula](../concepts/prefix-caching.md#physical-isolation-and-logical-accounting). |
| `accept_body_salt` | false | When no billing ID was supplied by the header or preprocessing, use the first 16 bytes of a domain-separated SHA-256 digest of a caller-supplied salt string as a little-endian ID. Malformed values, including strings outside 1–256 characters, report zero cached tokens and grant no history when selected. |
| `unsalted` | `physical` | Use the physical hit without recording history, choose `partition` for a separate shared partition within each domain, or choose `miss` to report zero without recording. |
| `pending_pressure` | `read_only` | If the pending key budget is full, keep the staged credit, choose `miss` for zero or `physical` for the final physical hit. |
| `tier_domains` | empty | Tiers mapped to the same name share a domain. Unmapped tiers share a separate default domain. |
| `block_tokens` | 64 | Positive logical block size in tokens, independent of the physical page size. |
| `snapshot.load` | unset | Read a required local file before serving. |
| `snapshot.save` | unset | Atomically publish history on drained shutdown. |
| `snapshot.domains` | unset | Export only the listed named domains. By default include all domains and the unmapped domain. |
| `ttl_seconds`, `retention_seconds` | 259200, 604800 | Freshness and background retention in seconds. Retention must cover the positive TTL. |
| `max_pages`, `max_records` | 16777216, 1000000 | Global limits in scoped page counts and range records. Pressure can evict a fresh record. |
| `max_bytes` | unset | Global soft limit for active index bytes. Spare allocation and process RSS are separate. |
| `max_pending_bytes` | 134217728 | Retained capacity of in-flight prompt key vectors in bytes shared across all domains of this billing policy (one shared budget; do not multiply by domain count). |
| `reclaim_budget` | 64 | Maximum number of history ranges reclaimed in a normal update or maintenance pass. |
| `max_scope_pages`, `max_scope_records` | effectively unlimited | Additional limits per domain and partition. All limits must be positive. |
| `extend_output` | true | Register complete continuation pages on successful generation. |

Only enable `shared` where all participating callers may reuse physical KV.
Logical partitioning controls reported usage and provides no physical isolation.
History is in memory during serving. Page limits count logical blocks per
scope, including shared keys. See [restart with prefix history](../operations/administration.md#restart-with-prefix-history)
for export and recovery.

#### Per-domain settings

Overrides inherit from the billing table. Every override must name a
domain in `tier_domains`. Up to 64 names of 128 bytes each are supported.
In a `--qos-config` file use `[billing.domains.NAME]`.

```toml
[router.qos.billing.domains.interactive]
basis = "history"
ttl_seconds = 604800
retention_seconds = 604800
max_bytes = 536870912

[router.qos.billing.domains.batch]
basis = "physical_and_history"
ttl_seconds = 86400
max_scope_pages = 65536
extend_output = false
```

Domains may override `basis`, `unsalted`, `extend_output`, freshness,
retention, page and record limits, active bytes and partition limits.
Physical namespace and logical block size are common to the model.
Each domain owns its index. Storage can be shared between salts inside a
domain. The router compares domain tails to enforce aggregate limits.

Reclamation consumes a bounded number of records. One record can own many
key blocks. If a write exceeds the budget the remaining work continues on
subsequent passes. The router skips further writes under unresolved
pressure. Requests exceeding the pending key budget cannot publish a
prompt or continuation. The default `read_only` policy keeps the hit
seen when staging. All three policies preserve the same scheduling and
generation behavior. Inspect the
[history counters](metrics.md#history) when sizing these limits.

### Role templates

Use `[roles.prefill]`, `[roles.decode]`, or `[roles.hybrid]`. An exact
`[roles.nodes.NAME]` override supplies the template for that node. Role
selection considers its explicit role, the node hint, the `role` label, and
then automatic placement. A `both` hint can select separate prefill and decode
templates. Configure both to obtain both groups.

| Key | Default | Constraint or unit |
| --- | --- | --- |
| `parallelism` | `{tp = 1, pp = 1, dcp = 1}` | Positive tensor, pipeline and decode context dimensions. Use `axes` for additional named dimensions |
| `replicas_per_node` | 1 | Number of replicas. The local template allocates `tp × pp` ranks per replica. Additional axes can overlap ranks |
| `tier`, `replica_tiers` | `default`, empty | One nonempty name per replica when specifying a list |
| `max_seqs`, `max_batch_tokens` | 16, 4096 | Positive per-replica and per-step limits |
| `available_kv_bytes`, `kv_backing` | unset, `auto` | Per-rank budget and `auto`, `host`, or `cuda` |
| `prefill_available_kv_bytes`, `decode_available_kv_bytes` | inherited | Optional base and total KV budgets for elastic P/D |
| `gpu_direct_rdma` | false | Require GPUDirect for a real CUDA replica. Otherwise inherit the [node setting](#network-kv-transfers) |
| `idle_gpu_utilization` | unset | Optional per-role expected idle GPU utilization ratio in `[0.0, 1.0]` (`0.0` explicitly disables; omitted inherits `model.idle_gpu_utilization`) |
| `host_local_slots`, `host_pool_slots` | 0, 0 | Alternatively use `host_local_bytes` and `host_pool_bytes` |
| `host_local_frontier_bytes`, `host_pool_frontier_bytes` | 0, 0 | Optional node-wide host Frontier Group budgets (`ByteSize`) shared across local cache domains (`HostLocal → HostPool → eviction`); `0` disables retention on that tier |
| `handoff_slots`, `handoff_staging_slots` | 16, 0 | Transfer concurrency limit (separate from host frontier retention; must be `>= max_seqs` on `prefill`/`both` and frontier-enabled `hybrid` templates) and host staging slots |
| `spec_width`, `adaptive_spec_widths` | 0, empty | Fixed width or array of `[max_batch, width]` pairs |
| `no_draft`, `enable_cuda_graph`, `prefill_bf16_attn_proj` | false | Model execution options |
| `prefill_chunk`, `lookahead` | 0, true | Explicit chunk cap and eligible advance submission |
| `prefill_coalesce_ms` | 2 | Non-sliding wait for loading prompt peers on an idle replica (bypassed when ready prefill tokens already reach `min(4096, max_batch_tokens / 2)`) or while a depth-1 prefill wave is in flight. Zero disables it. |
| `max_prefill_late_rows` | 2048 | [Automatic Late sizing](../components/engine.md#prefill-submission-and-packing) at 2048, disabled at zero, fixed otherwise |
| `enable_vision`, `with_preprocess` | false, false | Vision component and host worker |
| `max_outbound_pending_frames`, `max_outbound_pending_bytes` | 256, 16 MiB | Pending output bounds |
| `attach_storages` | true | Include eligible node storage |

See [image processing](../concepts/multimodal-processing.md) for `vision_batch` constraints
and [KV storage](../architecture/kv-cache.md) for pool ownership.

Automatic Prefill and Decode balancing considers only templates that fit
the reported local GPU inventory. An explicit role or device assignment
remains binding even if a different role would fit.

#### Symmetric P/D launch

For DeepSeek-V4.1, set `elastic_pd = true` on each participating role template
or set `KEEL_DEEPSEEK_V41_ELASTIC_PD=1` in the launching node environment.
For execution groups, put the switch in each `[roles.groups.template]`.
The switch on a standalone role template applies only to that template.
The default is off. This adapter option is independent of automatic
[loan planning](../components/qos.md#elastic-loans). Hybrid deployments
keep their ordinary launch path.

The adapter sets a 16,384-row, 512-member launch envelope, a 16,384-token
Prefill chunk and at least 512 handoff slots. Both base roles enable CUDA
graphs and attach the Vision component with a cache budget. The adapter
passes the initial role and both [resident limits](../design/elastic-prefill-decode.md#symmetric-profile-activation)
to the engine. Configure a compatible speculative schedule for both bases.
An elastic role can specify both byte budgets explicitly. Otherwise each
budget inherits `available_kv_bytes` from the matching `[roles.prefill]` or
`[roles.decode]` template, then the assigned template, then the other role.
This order also applies to each group on a mixed node. For example, with
`27136MiB` on `[roles.prefill]` and `44GiB` on `[roles.decode]`, both groups
receive that base and total regardless of their initial role.
If a single explicit role budget has no inherited counterpart, both roles
use that limit. Elastic launches require positive resolved budgets with
Prefill at most Decode, including inherited limits. Equal limits set the
common fixed pool cap even when the group template has a different local cap.
A larger Decode budget selects
[segmented KV](../design/elastic-prefill-decode.md#elastic-kv-storage).
Check the [driver offset restriction](../design/elastic-prefill-decode.md#elastic-kv-storage)
before using different budgets with a multi-plane layout.
For example, use `prefill_available_kv_bytes = "44GiB"` and
`decode_available_kv_bytes = "62GiB"` on a participating template. Both
counts round down to whole VMM slot groups. These budgets include other
device-backed cache kinds. Provision enough base capacity for the minimum
page count and check the active slot report after each transition.
Automatic Engram staging uses the launch envelope even on a base decoder.
Size any explicit staging override for the largest Prefill batch.
Account separately for handoff slots, host copies and peak device memory.
Keel deregisters the contracted segments before releasing the backing.
A failed deregistration retains the backing and retires the affected rail.
Use a matching VMM-capable engine and verify offload on each rank before
enabling automatic placement.

#### Explicit execution groups

Use `[[roles.groups]]` for a replica spanning several agents or for replicas
with different parallel layouts on one agent. Each entry describes one
logical replica. Set its unique `name`, ordered `members` and `template`.
The first member coordinates execution. Set `template.role` to `prefill`,
`decode` or `hybrid`, select at most one `tier`, leave `replica_tiers` empty
and keep `replicas_per_node = 1`. An explicit group uses its own complete
template. Its name becomes the endpoint on the coordinator.

For example, an adapter offering pipeline parallelism could use this
placement for two two-way tensor groups and a separate local replica on
the remaining devices of `west`. The selected engine must implement the
requested topology and the declared communication groups.

```toml
[[roles.groups]]
name = "pipeline"
rendezvous = "west:2384"
members = [
    { node = "west", gpus = 2 },
    { node = "east", devices = ["2", "0"] },
]
collectives = { stage0 = [0, 1], stage1 = [2, 3], lane0 = [0, 2], lane1 = [1, 3] }

[roles.groups.template]
role = "hybrid"
parallelism = { tp = 2, pp = 2 }

[[roles.groups]]
name = "local"
members = [{ node = "west", devices = ["0"] }]

[roles.groups.template]
role = "hybrid"
parallelism = { tp = 1 }
```

With inventory `["0", "1", "2", "3"]` on `west`, the allocator first
reserves device `"0"` for `local`, then allocates `"1"` and `"2"` to
`pipeline`. This choice is independent of where the fixed list occurs in
the file. Each member can specify either a positive `gpus` count or a
nonempty `devices` list. Supply `ranks` for a custom ordered mapping of
local to global ranks. Without either GPU setting, a rank list requests
one device per listed rank. Mock, dry-run and CPU-only execution retain
the rank mapping without allocating GPUs.

By default, ranks are consecutive in member order. Explicit mappings must
cover the dense global range exactly once. `collectives` maps engine-defined
names to ordered, nonempty, duplicate-free lists of global ranks. Ranks may
participate in several collectives. Each `rendezvous` value identifies an
engine-specific address and must be unique in the configuration. The engine
checks the address and any required topology constraints.

Omit `node` to ask the planner to choose a free, unnamed agent. Select
eligible inventories using `labels` (exact key/value pairs), `min_cpu_cores`,
`min_host_memory` (bytes or a size string) and `require_rdma` (at least one
advertised RDMA NIC). For example, one member may specify
`{ gpus = 4, labels = { rack = "red" }, require_rdma = true }`.
A NIC declaration does not verify a working data path.

A group uses distinct agents. Reuse an explicit node name across groups
to share a host, and omit that name from `roles.nodes`. The planner
reserves all groups connected by shared hosts in one batch. It matches
eligible agents against the complete batch to avoid using a restricted
host for an unconstrained member. A matching agent waits when no complete
placement is available. Independent batches can launch separately in
declaration order. Unmatched agents can use ordinary role templates.
A running workload keeps its placement until retirement.

Within one node, colocated templates contribute the maximum configured
budget for each host tier. Use either slots or bytes consistently for each
tier. The first template supplies the node's outbound limits independently of the model contract shared by the group. The first template
requesting preprocessing supplies the worker's cache and stash sizes.
Each distinct local cache domain receives an equal share of each host
tier, frontier budget, staging slot count and storage volume. Integer
remainders go to domains in order of first appearance. Each enabled
share must fit at least one complete slot or object. Multiple domains
use separate `domain-0`, `domain-1`, … storage subdirectories. A single
domain has one persistent layout. Staging and frontier pools require
compatible geometry within that domain.

#### Host frontier budgets

A fixed host Frontier Group requires one full model group per TP group; the
model adapter reports its per-rank and per-group size. Nonzero
`host_local_frontier_bytes` or `host_pool_frontier_bytes` below one full TP
group are rejected on non-mock deployments. For several local domains, size
each tier so that each domain can fit at least one group after division.
Host-only frontier retention works with `host_local_slots = 0` and
`host_pool_slots = 0`, never allocates persistent GPU frontier slots or
storage-tier frontier routes, and sizes the shared host exchange from
`handoff_slots`. Add this transient host allocation to the retained frontier
budgets. The following example configures TP4 host retention.

```toml
[roles.prefill]
parallelism = { tp = 4 }
handoff_slots = 16
host_local_frontier_bytes = "2GiB"   # node-local host RAM budget
host_pool_frontier_bytes = "8GiB"    # shared host pool budget
```

## Managed node

- `[node]` sets `name` (defaults to host identity), `master`
  (`master@tcp:127.0.0.1:19000`), `router_ep` (`router`), `control_ep` (`node`),
  `link_listen`, `link_advertise`, `transport_addr`, `role_hint`,
  `worker_threads` (4), and `heartbeat_interval_ms` (200). Labels live in
  `[node.labels]`.
- `[node.lifecycle]` controls [agent recovery and shutdown](../components/node.md).
  `on_disconnect` supports `rejoin` (default), `exit` and `await_controller`.
  `exit_on_kv_loss` defaults to false. Only enable it for an isolated worker
  with a process supervisor. After reporting permanent loss of KV access,
  the agent exits with an error so the supervisor can start a fresh process.
  The router keeps outstanding I/O fences. A replacement must use fresh memory.
  `on_sigterm` supports `graceful_shutdown` (default) and `immediate`.
  `shutdown_timeout_secs` defaults to 300. With local hooks,
  `shutdown_hook_reserve_secs` (default 0) reserves part of this interval for
  final callbacks. A positive reserve must be smaller than the graceful timeout.
  See [shutdown budgets](hooks.md#shutdown-budgets).
- Set `node.link_session_timeout_secs` and `cluster.link_session_timeout_secs`
  on both sides of a managed deployment. Each end independently expires an idle
  connection after 15 seconds by default. Account for the longest pause during
  device registration and page population. The workload startup deadline and
  router heartbeat settings do not override this transport deadline.
- `[hardware]` supplies distinct `cuda_devices` as strings, `host_kv_budget`,
  `enable_rdma`, `rdma_nics`, `gpu_direct_rdma`, and optional node-local
  `idle_gpu_utilization` (`[0.0, 1.0]`; highest precedence over role and model
  settings, with `0.0` explicitly disabling keepalive on that node).
- Registered GPU endpoints use direct access for both reads and writes;
  control direct GPU transfers and backing mode with `hardware.gpu_direct_rdma`
  and role `kv_backing`. For the ownership contract see
  [network KV transfers](#network-kv-transfers).
- A model adapter can extend `[hardware]` with its own fields, such as a
  local socket path and the engine interpreter and repository paths. The node
  advertises the configured socket path in the [inventory](../protocols/control-plane.md#joining-and-changing-roles);
  interpreter settings fall back to `python3` and `.` when unset.
- `hardware.storage_reserve_bytes` defaults to zero, which leaves configured
  volume limits unchanged. A positive value reserves local free space at
  inventory time. The node inspects existing directories, subtracts the
  reserve from available unprivileged space and assigns the remainder in
  declaration order, up to each `max_bytes`. Paths on the same device share
  the allowance. Reduced limits round down to whole GiB. Failed probes and
  zero budgets skip the volume. This check cannot coordinate concurrent
  allocators on other nodes or reclaim existing files.
- Each `[[hardware.storage]]` entry has a nonempty `path`, positive `max_bytes`,
  `priority`, and `scope`. Use a dedicated writable directory.

### Storage file lifetime

Each `[[hardware.storage]]` volume can set `file_lifetime`. The default
`persistent` opens named files. Their existence does not restore a directory
or its cached prefixes after startup. Use `ephemeral` for disposable local KV.

```toml
[[hardware.storage]]
path = "/nvme/keel-kv"
scope = "local"
priority = 0
max_bytes = "64GiB"
file_lifetime = "ephemeral"
```

The node applies this setting locally when opening the assignment. Shared
volumes cannot be ephemeral. Each pool gets private unnamed files. Closing
the last reference reclaims their storage even on a process kill. Workload
restarts open fresh files. Existing named files and directories remain
untouched. Check free space before switching modes. Unsupported anonymous
allocation fails the build. See [file regions](../components/transport.md).

### Network KV transfers

Set `node.transport_addr` to a reachable TCP address on each peer. A Unix
socket also works for local processes. Either `hardware.enable_rdma = true`
or a nonempty `hardware.rdma_nics` enables RDMA. The serving process fails
at fabric creation if the address is missing or process-local, native verbs support
is unavailable, or no rail starts. Check the startup log for the active rail
names. An empty NIC list selects the fastest usable physical ports on port 1. The same address
and backend checks apply to preprocessing fabrics configured under `cluster`.

With RDMA and a nonempty `hardware.cuda_devices` list, the node defaults
`hardware.gpu_direct_rdma` to true. Otherwise it defaults to false.
Set it explicitly to false for a host-only network path. When enabled, it
requires RDMA and a successful local GPUDirect probe. The node uses this
setting for shareable CUDA KV allocations as well. A real replica that
requires GPUDirect cannot use host backing or a node with GPUDirect disabled.
Managed Step workloads require the [node-owned CUDA VMM backing](../protocols/capability-negotiation.md).
The engine imports the allocation, while the node registers its original VA.
Each CUDA KV region must register on all active rails before engine attachment
when GPUDirect is enabled. Registration errors identify the KV kind, rank
and GPU. The [deployment checks](../operations/deployment.md#map-the-network)
also cover peer reachability.

## Standalone gateway

Reuse `[gateway]` and `[model]`. The gateway's `[cluster]` table uses `master`
to dial the router, `proc_name` (default `gateway`), `router_ep`, Link and
transport settings, `worker_threads` (4), `drain_timeout_secs` (30), and
`fixed_preprocess` (false). The process starts its own listener. Assign a
distinct gateway ID if the master also accepts HTTP traffic.

## CPU affinity and NUMA binding

`master.toml`, `node.toml`, and `gateway.toml` all support an `[affinity]`
table backed by [the topology-aware affinity planner](../../crates/keel-runtime/src/affinity.rs).
On startup, Keel intersects `sched_getaffinity(0)` with the container's
effective cgroup cpuset (`/sys/fs/cgroup/cpuset.cpus.effective` or
`/sys/fs/cgroup/cpuset/cpuset.effective_cpus`), groups allowed CPUs by NUMA
node and physical-core SMT sibling pairs, and resolves each GPU's PCI NUMA
node. Hardcoding raw OS CPU IDs is unnecessary across pods with different
cgroup CPU slices.

Before a node receives an assignment, `Deployment::provisional_replicas`
provides the rank groups for CPU reservation on the node and any colocated
master. The default groups consecutive devices with equal NUMA locality.
A deployment can supply other groups with `keel_serving::process::replica_affinity`.
Use the same grouping in any auxiliary process sharing that CPU plan.
An assignment supplies the exact endpoints, devices and parallel degrees for
the engine launch.

| Key under `[affinity]` | Default | Purpose |
| --- | --- | --- |
| `mode` | `auto` | `auto` plans and enforces topology-aware pinning; `off` disables `[affinity]` planning (unless `KEEL_PIN_CPUS=1` enables fallback pinning) |
| `os_reserve_cpus` | 16 | CPUs kept free across NUMA nodes for kernel IRQs, cluster filesystem, and OS daemons |
| `replica_cpus_per_rank` | 4 | Worker CPUs per GPU rank (`local_rank_count * replica_cpus_per_rank` pinned to the GPUs' local NUMA node(s)) |
| `node_cpus` | 16 | CPUs for the local Node daemon (`keel-node-link`, `keel-node-agent`, fabric transport) |
| `master_cpus` | 48 | CPUs shared by the [master event loops](../architecture/execution-model.md#event-loops-and-cpu-work), including `master-admin` |
| `auxiliary_cpus` | 16 | CPU budget for a deployment with a separate local host process. Zero disables the reservation |
| `preprocess_cpus` | 64 | CPUs for the local preprocessing, tokenization, and media worker pool |
| `pin_gpu_numa` | true | Confine each replica's worker CPUs to its assigned GPUs' PCI NUMA node(s) |
| `smt_pair_aware` | true | Keep physical-core SMT sibling pairs together instead of splitting cores across pools |
| `colocated_master` | false | Set `true` in `node.toml` when Master runs on the same pod so the node, auxiliary host and preprocessing worker reserve `master_cpus` |
| `colocated_node` | false | Set `true` in `master.toml` when Master runs on a GPU node so Master reserves replica, node and auxiliary host CPUs |
| `colocated_gpus` | 0 | Optional GPU count hint when `colocated_node = true` (0 auto-detects local GPUs) |

Allocation priority is deterministic: `os_reserve` → GPU replicas (with
per-rank disjoint sub-slices) → `node` → `master` (when present) → `auxiliary` →
`preprocess`. When a pod exposes fewer CPUs than the sum of requested budgets
(for example a 32-vCPU development host or CI container), pools scale down
proportionally so every active component receives at least one valid allowed
CPU and startup never fails.

Optional explicit overrides live under `[affinity.overrides]` (`os_reserve`,
`node`, `master`, `auxiliary`, `preprocess`) and `[affinity.overrides.replicas]`
(keyed by endpoint name such as `p0` or `d0`, or replica index `"0"`). Each
override accepts either an absolute Linux cpulist (e.g. `"7-14,103-110"`) or a
pod-relative slot list prefixed with `"rel:"` (e.g. `"rel:0-7"`).
Only active roles claim CPUs. The launcher skips the auxiliary pool unless
the deployment sets `HAS_AUXILIARY_HOST`. The affinity section and overrides
reject unknown keys. Set these at startup. The runtime editor excludes them.

When launching engine subprocesses, the node enforces the planned replica mask
in `pre_exec` via `sched_setaffinity`, exports `KEEL_REPLICA_CPUSET` (full
replica cpulist) and `KEEL_RANK_CPUSETS` (`;`-separated per-rank cpulists), and
defaults `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to `1`
when unset so host-wide CPU thread pools do not oversubscribe narrow rank slices.
Deployments that configure `adaptive_spec_widths` expose the resulting widths
to the engine through adapter-specific environment variables.
The DeepSeek adapter rejects a split Draft/Verify offer above five neural
proposals even when the configured width is smaller. It negotiates
[host Verify capacity](../protocols/engine-extensions.md#host-verify) separately.

## Process environment

The [launcher](../../crates/keel-serving/src/serving/execution.rs) reads
these variables when constructing the [execution plan](../../crates/keel-node/src/execution.rs).
Boolean switches accept 0 or 1. Counts and microseconds are unsigned integers.

| Variable | Effect |
| --- | --- |
| `KEEL_SUFFIX_POLICY` | CLI suffix selection at startup, `static` (default) or [`adaptive`](../concepts/speculative-decoding.md#adaptive-suffix-selection). Requires suffix proposals to be enabled. Embedded hosts can set `SpeculationOptions::adaptive_suffix` (default `false`). |
| `KEEL_SUFFIX_DRAFT_MAX_TOKENS` | Per-replica CPU suffix proposal limit, capped by the selected host Verify capacity. For seven proposals on the DeepSeek adapter, set both this variable and `KEEL_DEEPSEEK_V41_MAX_HOST_VERIFY_TOKENS` to `7` and keep `--spec-width 5`. With wider host capacity and CUDA graphs enabled, the adapter supplies a single capture tier for a fixed neural width unless the operator sets `KEEL_DEEPSEEK_V41_ADAPTIVE_SPEC_WIDTHS`. This keeps both Verify widths available. Accepts an unsigned 16-bit integer, default `5` for step-mode CLI deployments (`0`/`false`/`no`/`off` disables). Read by the CLI at startup. Requires a positive split speculative width and [host Verify support](../protocols/engine-extensions.md#host-verify). See [suffix lookup and thresholds](../concepts/speculative-decoding.md#cpu-suffix-proposals) for window limits, tenant isolation and mixed batches. |
| `KEEL_SPEC_DEPTH2_DRAFT` | Controls [queuing Draft behind Verify](../concepts/speculative-decoding.md#queuing-draft-behind-verify) at CLI startup. Defaults to `128` (`chain_max_members = 128`) for step-mode deployments when unset or `1`/`true`; accepts `0`/`false`/`off` to disable or an explicit integer member ceiling. Requires the negotiated `vendor.keel.spec_depth2_draft` capability. |
| `KEEL_PIPELINE_DEPTH` | The Python coordinator collects up to this many ready commands per pass (default 2, minimum 1), capped at 32 and the session ticket limit. |
| `KEEL_COORDINATOR_SPIN_US` | Idle command-ring spin in the Python step coordinator. Defaults to `KEEL_IPC_SPIN_US`, then 150 µs. Zero disables spinning. A ready speculative step never waits for a partner. |
| `KEEL_DEDICATED_ROUTER` | Enabled by default (`1` or `true`) for master and all-in-one. Set `0` or `false` to run the router on the cluster loop with Link. The master admin loop stays separate |
| `KEEL_PIN_CPUS` | Fallback affinity switch that plans pinning from allowed CPUs and local topology. Disabled by default. When set to `1`, bypasses `[affinity]` topology planning and overrides, and takes precedence over `mode = "off"`. |
| `KEEL_TRANSPORT_CPUS` | CPUs for a pinned fabric under the `KEEL_PIN_CPUS=1` path, default 1. Zero inherits affinity. Ignored by `[affinity]` planning. |
| `KEEL_ENGINE_HOST_CPUS` | Shared CPU set size for launched engines under the `KEEL_PIN_CPUS=1` path. Zero inherits affinity. Ignored by `[affinity]` planning. |
| `KEEL_EXTRA_WORKERS` | Additional OS threads, default 0. The compute permit count stays at `worker_threads` |
| `KEEL_ROUND_US` | Soft time budget per loop round. Zero disables the time limit. Task and source budgets remain active |
| `KEEL_SPIN_US` | Fixed spin window. Omit for adaptive spin or set to zero to disable spinning |
| `KEEL_ROUTER_SPIN_US` | Override the spin window on a dedicated router loop |
| `KEEL_LATENCY_STATS` | Collect loop histograms and report busy time, spin hits, and p99 bucket bounds at shutdown |

Each process plans independently. Give colocated processes separate CPU masks
before enabling affinity. See [runtime scheduling](../components/runtime.md)
and [worker lanes](../components/thread-pool.md).

## Observability

Master, node and gateway TOML files accept the following local settings.
The default launcher logs structured request starts, terminal summaries,
system events and warnings to stderr. Service startup messages can also
appear on stderr. Use a private log directory for JSON Lines files.

```toml
[observability]
enabled = true
level = "info"
format = "json"
stderr = true
sample_ratio = 0.01
queue_capacity = 8192
history_capacity = 16384
memory_mb = 64
file_size_mb = 256
max_files = 8
slow_ttft_ms = 5000
slow_output_gap_ms = 1000
stalled_request_ms = 30000
# directory = "/var/log/keel"
# otlp_endpoint = "http://127.0.0.1:4318/v1/traces"  # master only

[observability.modules]
# router = "debug"
```

Levels are `trace`, `debug`, `info`, `warn` and `error`. A module key names
the event component, such as `router`, `gateway` or `engine`. Access summaries
and audit events bypass the level filter. The recording ratio controls
detailed events and OTLP sampling. Normal managed stage records remain in
the registry and configured history. Set the component to debug or trace
to include request stage events in its console output. Set any slow or
stall threshold to zero to disable that check.

`stalled_request_ms` controls the diagnostic alert for a gap in progress.
For recorded `prefill_queue` and `prefill` stages, the interval is multiplied
by `clamp(ceil(prompt_tokens / 262144), 1, 4)`. A 1 Mi-token prompt therefore
uses 120 seconds at the 30-second default. Unknown lengths and decode use
the base interval. This alert never cancels requests or extends queue,
handoff or transport deadlines.

Use `text` for a human-readable log format. Rotation keeps up to `max_files`
per sanitized process name including the current file, numbered from zero.
Give processes distinct names and directories. Capacity is bounded by both
record counts and estimated bytes. See [data flow and limits](../operations/observability.md)
and the master-only [ClickHouse and spool tables](history.md).

`KEEL_OBSERVABILITY=off` disables the recorder, `on` enables it, and
`trace` requests full sampling and trace level. Omit it to honor the file.
Configure `[gateway].trust_traceparent` only for authenticated upstreams.
It defaults to false. Use [temporary overrides](admin-api.md#temporary-overrides)
for a bounded diagnostic session.
