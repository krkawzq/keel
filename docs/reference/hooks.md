# Cluster event and lifecycle hooks

Configure up to 32 top-level `[[hooks]]` entries per service at startup.
`master.toml`, `node.toml` and `gateway.toml` configure the local instance.
The `all-in-one` subcommand accepts `--hooks-config FILE` with only the
`[[hooks]]` array; managed services configure `[[hooks]]` in `master.toml`,
`node.toml`, or `gateway.toml`; Rust embeddings set `StandaloneConfig::hooks`.
Empty configurations start no hook
workers. The master never distributes commands. Runtime configuration reads
and writes exclude hook settings.

Use a cluster subscription to observe the router journal. Use a local hook
to prepare a service or to wait for local cleanup. For automatic cleanup of
local KV files, set [file_lifetime](configuration.md#storage-file-lifetime)
to `ephemeral`. It also handles exits that cannot run any handler.

## Register a subscription

This example checks that a ready event reaches an external process. It
requires GNU grep at the given path.

```toml
[[hooks]]
name = "check-ready"
event = "cluster.ready"
type = "exec"
command = ["/bin/grep", "-q", "cluster.ready"]
```

Each cluster subscription uses one exact name from the
[journal](../../crates/keel-router/src/router/lifecycle/journal.rs).
Examples include `cluster.node_suspected`, `cluster.node_recovered`,
`cluster.node_lost`, `cluster.workload_failed`, `cluster.capacity_requested`
and `cluster.operation_failed`. Multiple entries can subscribe to the same
event. Registration observes future events only. Subscribing does not
enable a policy. For example, the default lifecycle policy emits capacity
requests when [request_replacement](configuration.md) is enabled.

| Field | Meaning |
| --- | --- |
| `name` | Unique 1–64 character identifier using ASCII letters, digits, dots, underscores and hyphens |
| `event` | Exact journal or lifecycle event name |
| `mode` | `async` (default), `wait` or `gate` as allowed below |
| `filter` | Local events only. Optional arrays `role`, `reason` and `outcome` |
| `type` | `exec` or `embedded` |
| `command` | Required for exec. A nonempty array containing the executable followed by literal arguments |
| `pass_env` | Exec only. Names of local environment variables to copy when present. Defaults to empty |
| `labels` | Cluster events only. Node label keys to copy when present. Defaults to empty |
| `queue_capacity` | Waiting events per subscription, 1–1024, default 64 |
| `timeout_secs` | Deadline per attempt, 1–3600, default 30 |
| `max_retries` | Additional attempts per delivery, 0–10, default 0 |
| `cooldown_secs` | Delay after a terminal outcome before taking the next event, 0–86400, default 0 |

Both name lists accept up to 64 distinct nonblank entries of up to 128
bytes each, excluding NUL and equals signs. The service validates settings
at startup. It resolves executables at delivery time.

## Local lifecycle

For example, record completion on the worker after a successful shutdown.
Install the executable before starting the worker. It reads the event from
stdin and must finish within the remaining deadline.

```toml
[node.lifecycle]
on_sigterm = "graceful_shutdown"
shutdown_timeout_secs = 300
shutdown_hook_reserve_secs = 10

[[hooks]]
name = "record-worker-exit"
event = "service.stopped"
mode = "wait"
type = "exec"
command = ["/opt/keel/hooks/record-exit"]
timeout_secs = 5
max_retries = 1

[hooks.filter]
role = ["node"]
reason = ["sigterm", "sigint", "admin_shutdown"]
outcome = ["graceful"]
```

Every event accepts `async`. Each asynchronous subscription has an
independent serial worker. A full queue drops that notification.
`wait` and `gate` run in declaration order for a transition without a
queue or cooldown. The lifecycle owner waits for each result. A failed
`wait` records the failure and continues. A failed `gate` rejects startup
or the current assignment and follows the normal failure path. Reactor
callbacks only publish notifications.

| Events | Additional modes | Scope and timing |
| --- | --- | --- |
| `service.starting` | wait, gate | After validation and local hook setup, before role initialization |
| `service.bound`, `service.ready` | | Local assembly and first observed readiness. Managed node readiness includes registered standby |
| `service.stopping`, `service.stopped` | wait | Stop intent and completion of local role cleanup. The latter runs before the supervisor returns |
| `service.failed` | | Supervisor returned a startup or runtime error |
| `node.connected`, `node.registered` | | Accepted hello and publication of the registration probe |
| `node.disconnected`, `node.rejoining`, `node.fenced` | | Managed session loss, retry and fencing |
| `node.standby`, `node.shutdown_requested` | | Agent enters standby or observes exit intent |
| `workload.starting` | wait, gate | Managed assignment preflight before the workload factory |
| `workload.built`, `workload.ready` | | Factory success and successful workload registration |
| `workload.draining`, `workload.drained` | | Admission closes and the local quiescence barrier is acknowledged. Pauses can also reach this barrier |
| `workload.stopping`, `workload.stopped` | wait | Active teardown start and completion after transport retirement, before stop acknowledgement |
| `workload.failed` | | Local assignment build, registration or execution failure |
| `storage.opened`, `storage.failed` | | File pool opened, failed to open, or failed to confirm release |
| `storage.released` | wait | File references for one pool have been released at teardown |

Service events apply to `master`, `node`, `gateway`, `router`,
`standalone_node` and `all_in_one`. Node and workload events require a
managed node. Storage events apply where a node opens file pools. Only
the managed master accepts `cluster.*`, in asynchronous mode.
Workload stops can occur many times in one service. An interrupted build
can skip ready and active teardown. A failed local configuration or local
lifecycle handler factory stops startup before hooks run; a failed cluster
embedded handler factory fails master assembly after `service.starting`.
Forced termination cannot guarantee callbacks.

Each filter matches any listed value. All nonempty filters must match.
Missing event fields fail nonempty filters. Reasons include `sigterm`,
`sigint`, `host_shutdown`, `admin_shutdown`, `disconnect`, `fenced`,
`startup_failure`, `runtime_failure`, `workload_stop`, `reassign` and
`drain_timeout`. Outcomes are `graceful`, `forced`, `timeout`, `failed`
and `interrupted`. For managed nodes a graceful final result requires
controller confirmation and, for an active assignment, local drain evidence.
A stop receipt does not guarantee that all cached data migrated.

Local programs receive `hook`, `event`, `delivery_id`, `attempt`,
`service_id`, `role`, `timestamp_ms`, `remaining_ms` and `payload`.
The [typed schema](../../crates/keel-serving/src/hooks/event.rs) includes
bound endpoints, available node and generation IDs, reason, outcome,
`drain_completed`, `quarantined` and a storage list. A storage event selects
one pool. Its path describes the directory, including any domain suffix.
`owned` means the backing is private to this pool. It never grants permission
to delete a directory or another generation's files. `released` applies to
the local backing. Preserve generation and incarnation in external records.
For embedded handlers implement `Deployment::lifecycle_hook` and return a
`LifecycleHook` or a stateful closure over `LifecycleRequest` and `HookContext`.

## Shutdown budgets

The first local stop starts a monotonic deadline. Attempts use the smaller
of the configured timeout and the remaining budget. Backoff must fit too.
An exhausted budget skips pending ordered actions and records the skip.
On a managed node `shutdown_hook_reserve_secs` shortens the local signal
drain budget, leaving time for teardown and final callbacks. It defaults
to zero. Immediate mode provides no time for ordered exit hooks.
The router's own deadline still applies to administrative operations.
Keep synchronous work short enough for both deadlines. The master uses
the configured drain interval capped at 30 seconds for exit hooks.
Shutdown gives local asynchronous queues up to 250 ms within the budget
before requesting cancellation. Use `wait` for required cleanup.
Allow external supervisor slack for kernel I/O, child reaping and cooperative
Rust handlers. No callback can delay a forced process kill.

## Execution contract

An exec handler runs in the service working directory with the service's OS
permissions and a cleared environment plus `pass_env`. Use absolute paths.
Keel passes argv directly without shell expansion. Protect the config and
executables like the service binary. Treat event values as untrusted data.
Free-form details can contain sensitive information. Keep credentials out
of arguments and labels. The process group supports cleanup. It provides no sandboxing.

Read one newline-terminated UTF-8 JSON object from stdin. For cluster events the same fields
are available to embedded handlers as a borrowed `HookRequest`.

```json
{
  "hook": "check-ready",
  "event": "cluster.ready",
  "delivery_id": "check-ready:718:9",
  "attempt": 1,
  "timeout_secs": 30,
  "record": {
    "epoch": "718", "sequence": 9, "timestamp_ms": 1797277410000,
    "node_id": 2, "incarnation": 71, "generation": 1,
    "operation": null, "kind": "Ready", "detail": ""
  },
  "node": {
    "name": "worker-1", "labels": {},
    "assignment": [{"role": "Decode", "tier": "general", "tp": 4}]
  }
}
```

`record` uses the [journal schema](admin-api.md#watch-cluster-events).
Preserve 64-bit integer precision. Capacity requests carry the node loss
reason or `WorkloadFailed` in `detail`. The optional `node` snapshot is null
when the directory entry is gone. An unknown assignment is null. Each
assigned replica contributes its role, optional tier and tensor parallel
size at the time of the event. Temporary tier borrowing does not rewrite
the assigned tier. Backend options, model settings and device paths are
excluded.

Exit zero with empty stdout for success, or return one JSON object on
stdout with a single `status` field. Accepted replies are
`{"status":"success"}`, `{"status":"retry"}` and `{"status":"reject"}`.
A rejection, malformed reply or output over 16 KiB is terminal. Stderr
is discarded. Nonzero exits, launch or pipe errors, timeouts and explicit
retry replies use the configured retry budget. The delay doubles from
one second up to 60 seconds. The executor terminates the private process
group on completion, timeout or cancellation. Handlers must stay in that
group and finish their work before exiting.

The attempt deadline includes request serialization and command setup.
If the deadline expires before spawn, the executor reports a timeout and
does not start the handler. A shutdown request takes precedence and
cancels the attempt.

For `embedded` cluster events, implement
[`Deployment::embedded_hook`](../../crates/keel-serving/src/serving/mod.rs).
The factory receives the startup config and subscription name. Return a
boxed [Hook](../../crates/keel-serving/src/hooks/mod.rs) implementation or a
stateful `FnMut(&HookRequest, &HookContext) -> HookOutcome`. The same API
is available through `keel_models::custom::hooks`. Unknown handlers fail
startup. Each handler runs serially on its own thread. Check
`context.cancelled()` and set I/O deadlines from `context.deadline`.
Rust handlers must cooperate with cancellation. A late return counts as
a timeout. A caught panic fails the delivery. Use exec for process isolation.

## Delivery and monitoring

For cluster subscriptions the router tries to enqueue a snapshot without waiting. Each hook processes
its queue in order, including retries. A full queue drops the incoming
event for that hook. Shutdown cancels active work and abandons queued
events. Queues, counters and history live in memory. A restart starts a new
epoch. The ID `<hook>:<epoch>:<sequence>` stays constant across attempts of
the same delivery. A timeout may occur after an external effect. Consumers
that change external state must persist deduplication keys and reconcile
against current desired state. Use the [snapshot and event stream](admin-api.md#watch-cluster-events)
for an independent controller that must detect gaps or survive master loss.

Read `GET /admin/v1/runtime/hooks` or run `keel-deepseek-v41-serve admin runtime hooks`.
The `hooks` array includes cluster and local master handlers. The `nodes` array
contains the latest matching managed worker reports with age, incarnation,
generation, counters and last attempt summaries. Reports are best effort.
Use `ServingHandle::hook_status()` for local lifecycle status in an embedding.
Final deliveries also log locally on stderr after telemetry teardown.
Each master row reports worker liveness, queue capacity, accepted, pending (including
in-flight and retry waits) and dropped counts. Under `state`, `succeeded`
and `failed` count terminal deliveries, `retries` counts scheduled retries,
`active` identifies the current attempt, and `recent` holds up to 16 completed
attempts with start and elapsed times in milliseconds. Failed attempts
also emit `hook.failure`. The status view excludes commands, environment
values, payloads and child output.
