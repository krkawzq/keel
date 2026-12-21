# Command-line reference

`keel-deepseek-v41-serve` accepts a subcommand followed by options. The master,
managed node, and standalone gateway each load their own
[TOML configuration](configuration.md). Omitting `--config` selects built-in
defaults. For online changes see the [runtime commands](../operations/runtime-configuration.md).
Specify `--help` for a synopsis or `admin --help` for management commands.
Each deployment lists its own direct-launch flags under
`MODEL-SPECIFIC STANDALONE FLAGS`. Managed processes read these settings
from the corresponding model, hardware or role tables.

## Managed processes

| Command | Purpose | Options after the subcommand |
| --- | --- | --- |
| `master` | Router, admin server, optional UI and embedded gateway | `--config`, `--link-listen`, `--link-advertise`, `--admin-bind`, `--webui-bind`, `--gateway-bind`, `--no-gateway`, `--mock` |
| `node` | Report inventory and apply assignments | `--config`, `--master`, `--name`, `--role-hint`, `--link-listen`, `--link-advertise`, `--transport-addr` |
| `gateway` | Separate HTTP listener | `--config`, `--master`, `--bind` |
| `admin` | Query or update a managed cluster | `--master-http URL` followed by an [administration command](../operations/administration.md) |

`--master` takes a Link peer such as `master@tcp:127.0.0.1:19000`.
`--master-http` takes an HTTP base URL and defaults to `http://127.0.0.1:19080`.

## Cluster administration

Run `keel-deepseek-v41-serve admin [--master-http URL] <command>`. A node argument
accepts a name or numeric node ID. Use `status` to obtain the master epoch
and the IDs and generations of the current instances. The
[administration guide](../operations/administration.md) walks through a
maintenance window.

| Command | Options | Effect |
| --- | --- | --- |
| `runtime` | | Read master runtime configuration and revision |
| `runtime nodes` | | Read node tuning acknowledgments |
| `runtime hooks` | | [Master and worker hook status](hooks.md#delivery-and-monitoring) |
| `runtime plan REV NODE_ID` | | Preview a template assignment for `NODE_ID` at revision `REV` |
| `runtime validate REV FILE`, `runtime apply REV FILE` | | Validate or apply runtime JSON changes at revision `REV` |
| `runtime rollback REV`, `runtime reset REV` | | Roll back or reset runtime configuration at revision `REV` |
| `delivery` | | Local embedded gateway delivery metrics by tier |
| `chunk-cache [WORKER]` | | Tokenization cache directory or one worker by process name |
| `status`, `nodes`, `node NODE` | | Cluster snapshot (`status` and `nodes` both return the full cluster snapshot) or one node |
| `health NODE`, `dependencies NODE` | | Health and admission blockers or remaining work |
| `cordon NODE`, `resume NODE` | | Block or restore admission |
| `pause NODE` | `--scope compute\|all`, `--timeout`, `--on-timeout` | Wait for idle compute or full quiescence while preserving the assignment |
| `drain NODE` | `--preview`, `--target paused\|workload-stopped\|node-shutdown\|deregistered`, drain options | Preview or run a drain |
| `stop-workload NODE`, `restart-workload NODE`, `shutdown NODE` | Drain options | Drain to standby, start a new generation after draining, or stop the agent |
| `start-workload NODE` | `--spec JSON` or `--spec @file` | Start a workload with an optional explicit assignment |
| `deregister NODE` | | Remove a node from membership |
| `migrate-kv NODE` | `--preview`, `--mode copy\|move\|evacuate`, `--target NODE`, migration options | Plan or run a cache transfer |
| `operations`, `retired-nodes`, `migrations` | | Inspect operations, retirement reports or migrations |
| `operation ID` | `--watch`, `--expected-epoch E` | Inspect an operation or print changes through completion |
| `cancel-operation ID` | `--wait`, `--expected-epoch E` | Request cancellation and optionally wait for it |
| `events` | `--follow`, `--after SEQUENCE`, `--epoch E` | Read a journal page or follow new events |
| `resource REPLICA GEN` | `--lock`/`--unlock`, `--lock-role`/`--unlock-role`, `--lock-tier`/`--unlock-tier`, `--preemptible`/`--no-preemptible`, `--adopt-current`, `--clear-limits`, `--prefill N`, `--decode N`, `--prefill-pages N` | Lock automatic movement or replace admission limits for a replica at role generation `GEN` |
| `role REPLICA GEN ROLE [TIER]` | `ROLE` is `prefill`, `decode`, or `hybrid` (`TIER` required for `decode` and `hybrid`), optional `--restart` | Drain and switch one replica's role at role generation `GEN` |
| `recover REPLICA` | `--force-cold` | Clear quarantine and trigger recovery for one replica |

Node actions accept `--expected-epoch E`, `--expected-incarnation I` and
`--expected-generation G` to bind a command to the observed workload.
Supply a stable `--request-id ID` when retrying the same command. Omitted
settings come from the master. Check the [admin API](admin-api.md) for
default values and the scope of request deduplication.

Use `--wait` on node actions to obtain the final operation as one JSON
document. A preview creates no operation and excludes `--wait`. Waiting or
watching a failed, cancelled or timed-out operation exits with an error.
A successful cancellation is a normal outcome for `cancel-operation --wait`.
Without waiting, a successful submission only confirms acceptance.
`operation --watch` and `events --follow` emit newline-delimited JSON.
Interrupting either command leaves the server operation running.

**Drain options.** Set `--requests finish` or `--requests cancel`, choose
`--cache retain`, `--cache evacuate` or `--cache discard` where the target
permits it, and specify a deadline with `--timeout`. Durations combine one
integer and one unit, for example `500ms`, `30s`, `5m` or `1h`.
`--on-timeout` accepts `keep-waiting`, `abort` or `force`. These options
control the master operation. A blocked operation with `keep-waiting` can
outlive its deadline.

**Migration options.** These also apply when evacuating cache during a drain.

| Option | Value |
| --- | --- |
| `--max-tier` | `none`, `gpu`, `host_local`, `host_pool` or `storage:N` |
| `--target-policy` | `auto_fallback` or `explicit:TIER` |
| `--include-shared` | Include shared storage in the selected range |
| `--source-replica`, `--source-pool`, `--source-region` | Numeric source ID |
| `--target-node`, `--target-pool` | Numeric destination ID. With `migrate-kv`, `--target NODE` resolves a name to a node ID instead of specifying `--target-node` |
| `--max-in-flight-batches`, `--max-slots-per-batch` | Positive counts |
| `--max-in-flight-bytes`, `--max-batch-bytes`, `--bandwidth-bytes-per-sec` | Positive byte or byte-per-second budgets |

## Request diagnostics

Use the [master observability API](admin-api.md#observability) through the
same `admin --master-http URL` option as other control commands.

```sh
keel-deepseek-v41-serve admin requests --active --older-than 10s --stalled-for 3s
keel-deepseek-v41-serve admin requests --active --node 42 --stage prefill_queue
keel-deepseek-v41-serve admin request "$REQUEST_ID" --source history --limit 500
keel-deepseek-v41-serve admin logs --component router --level warn
keel-deepseek-v41-serve admin incidents --limit 50
keel-deepseek-v41-serve admin metrics
keel-deepseek-v41-serve admin diagnostics dump
```

`requests` defaults to terminal summaries. Use the 32-digit hexadecimal
`X-Request-Id` value for `request ID`. Record queries support
`--source memory|history`, `--model`, `--tier`, `--component`, `--event`,
`--stage`, `--level`, `--outcome`, `--since-us`, `--before-us` and `--limit`.
On lists, `--request-id` selects one request. With `requests --active`,
`--node` and `--stalled-for` select requests by reported location or lack
of progress. `--older-than` computes a `--before-us` cutoff using the CLI
host clock. Relative times accept an integer with `ms`, `s`, `m` or `h`.

`metrics` prints Prometheus text. `diagnostics dump` collects recorder status,
cluster state, active requests, incidents and management events in one JSON
document. Snapshots are read sequentially. If an endpoint is unavailable the
command marks the missing section and exits with an error. Store diagnostic
output in a location restricted to operators.

```sh
keel-deepseek-v41-serve admin observability
keel-deepseek-v41-serve admin observability set --component router --level debug --duration 5m
keel-deepseek-v41-serve admin observability set --sample-ratio 0.1 --duration 1h
keel-deepseek-v41-serve admin observability set --request-id "$REQUEST_ID" --duration 60s
keel-deepseek-v41-serve admin observability reset
```

Each `set` replaces the current [temporary override](admin-api.md#temporary-overrides).
The duration accepts integer seconds, minutes or hours up to 24 hours.

## Direct launch

`all-in-one` is the direct-launch CLI subcommand and starts a local router,
node(s), and gateway in one process. Both `all-in-one` and the managed `master`
serve their configured model, while the managed `node` subcommand receives
assignments from the master. Separate standalone `router`, `gateway`, and `node`
roles are available only through the Rust embedding API (`ServeMode` and
`StandaloneConfig`). The following flags belong to `all-in-one`.

For a split all-in-one cluster with device-backed managed KV, pass
`--enable-rdma --gpu-direct-rdma` or select the ports with
`--rdma-nics NIC[,NIC...] --gpu-direct-rdma`. The two local node masters
exchange device pages through separate network peers. A missing direct
registration fails startup. Host KV and a single hybrid group can use the
default loopback transport. The all-in-one launcher assigns its own control
ports even when `--transport-addr` is set.

| Area | Options | Behavior |
| --- | --- | --- |
| HTTP | `--bind`, `--gateway-id`, `--tier` | Defaults to `127.0.0.1:8000`, ID 1, tier `default` |
| Link | `--proc-name`, `--link-listen`, `--link-advertise`, `--router-peer`, `--router-ep` | The direct router peer defaults to `router@tcp:127.0.0.1:9000`. `--router-addr` aliases `--router-peer` |
| Data movement | `--transport-addr`, `--enable-rdma`, `--rdma-nics`, `--gpu-direct-rdma` | A comma-separated NIC list enables RDMA. Set a TCP or Unix transport address. GPUDirect is opt-in and requires RDMA. See [startup checks](configuration.md#network-kv-transfers). All-in-one allocates a private loopback TCP control port for each RDMA Fabric |
| Model | `--model-path`, `--model-id`, `--python-bin`, `--vllm-keel-dir` | Model assets and engine runtime paths |
| Backend | `--mock`, `--dry-run` | Mutually exclusive. Only the mock can synthesize checkpoint metadata |
| Groups | `--role`, `--tp`, `--replicas`, `--cuda-devices`, `--replica-tiers` | Accepts `prefill`, `decode`, `both`, or `hybrid`. `all-in-one` creates both Prefill and Decode groups unless `hybrid` is selected |
| Prefill packing | `--prefill-coalesce-ms`, `--max-prefill-late-rows` | Defaults to 2 ms and 2048 (automatic). See [packing](../components/engine.md#prefill-submission-and-packing). |
| Step limits | `--max-seqs`, `--max-batch-tokens`, `--prefill-chunk`, `--no-lookahead` | Defaults are 16 sequences, 4,096 tokens, no explicit chunk cap, and lookahead enabled |
| Execution | `--enable-cuda-graph`, `--prefill-bf16-attn-proj`, `--startup-timeout-secs`, `--idle-gpu-utilization` | Startup timeout defaults to 600 seconds. `--idle-gpu-utilization` sets an optional engine-side target ratio in `[0.0, 1.0]` (disabled by default; `0` disables) |
| Draft | `--no-draft`, `--spec-width`, `--adaptive-spec-widths` | Use a fixed width or ordered inclusive limits such as `64:4,256:3` |
| Auxiliary host | `--engram-uds`, `--engram-staging-bytes` | Local auxiliary host socket and per-replica staging capacity |
| KV | `--page-tokens`, `--available-kv-bytes`, `--kv-backing` | Page size defaults to 64 tokens. Backing accepts `auto`, `host`, or `cuda` |
| Handoff | `--handoff-slots`, `--handoff-staging-slots` | Defaults to 16 state slots and no host staging slots. Prefill and frontier-enabled hybrid replicas need at least one state slot per sequence |
| Host pools | `--host-warm-slots` or `--host-warm-bytes`, `--host-cold-slots` or `--host-cold-bytes` | Choose one sizing method per pool |
| Host frontiers | `--host-local-frontier-bytes`, `--host-pool-frontier-bytes`, `--min-frontier-branch-tokens` | Node-wide host Frontier Group budgets per cache domain (`HostLocal → HostPool → eviction`, `0` disables); `--min-frontier-branch-tokens` (default `512`, `0` disables) sets the minimum restored cursor for host frontier or partial-page branch reuse independently of `--min-gather-tokens` |
| Storage | `--storage-pool PRIORITY:DIR:SIZE` | Repeatable. A bare size here counts MiB |
| Placement | `--qos-config`, `--cost-config`, `--min-gather-tokens` | Direct configuration files contain the inner table fields without the enclosing `router` prefix |
| Handoff timing | `--handoff-select-lead-steps`, `--handoff-transfer-lead-steps` | Select at least as early as transfer. Defaults to 2 for select and 1 for transfer |
| Prefill | `--prefill-cost-exponent`, `--prefill-planning-horizon-steps`, `--prefill-min-chunk-tokens` | Set the [rolling cost policy](configuration.md#prefill-cost-policy) |
| Images | `--enable-vision`, `--no-vision`, `--media-buffer-bytes`, `--media-fetch-timeout-ms`, `--media-url-text-fallback`, `--media-max-images`, `--media-max-bytes` | [Image processing and URL fallback](../concepts/multimodal-processing.md) |
| Preprocessing | `--with-preprocess`, `--fixed-preprocess`, `--preprocess-ep`, `--stash-bytes`, `--chunk-cache-bytes`, `--chunk-fetch-timeout-ms` | Worker selection, temporary media, and tokenization cache |
| Output | `--max-outbound-pending-frames`, `--max-outbound-pending-bytes` | Defaults to 256 frames and 16 MiB |
| [Constraint compilation](configuration.md#constraint-compiler-pool) | `--constraint-pool-config FILE` | Local `[constraint_pool]` table for all-in-one |
| [Lifecycle hooks](hooks.md) | `--hooks-config FILE` | Local `[[hooks]]` for `all-in-one` |
| Process | `--worker-threads`, `--drain-timeout-secs` | Defaults to 4 workers and 10 seconds |

See the [argument parser](../../crates/keel-serving/src/serving/cli.rs)
for accepted value formats. A deployment that requires a separate local host
process provides its own auxiliary host binary.
