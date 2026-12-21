# Monitor a cluster

Start with the gateway that serves the request. Check its `/ready` route and
send a small request for the affected model and tier. Then inspect placement
and delivery separately. The master admin port has its own `/health` handler
that only checks the listener.

See [request diagnostics](observability.md) for access logs, trace identity,
alerts, data retention and the optional history backend.

## Read the dashboard

Set `webui_bind = "127.0.0.1:19081"` in the master's `[cluster]` table or use
`--webui-bind 127.0.0.1:19081`. The listener is disabled by default. Open
[the overview](http://127.0.0.1:19081/) on the same host or through a private
tunnel. The read-only listener has no built-in authentication. Snapshots can
disclose node names, labels, model identifiers, request IDs and timing.
Restrict access to trusted operators. Keep the writable admin port private.

| View | Source | What to check |
| --- | --- | --- |
| Overview | `/admin/v1/cluster?view=summary`, `/admin/v1/delivery` | Traffic and delivery, connectivity, workload, admission blockers, health, available replica roles, queue pressure and free KV slots |
| Nodes and replicas | `/admin/v1/cluster` | Full node and replica registrations, hardware, workload, health, available replica roles and free KV slots |
| Replica pressure | `/admin/v1/cluster?view=summary` | Per-replica concurrency, prefill and decode throughput, prompt page budgets and GPU workspace occupancy |
| Requests | `/admin/v1/requests`, `/admin/v1/requests/{request_id}` | Active work, terminal summaries, request fields and cross-process timelines |
| Logs and Incidents | `/admin/v1/logs`, `/admin/v1/incidents` | Structured events, warnings, errors and slow requests |
| Runtime & metrics | `/metrics`, `/admin/v1/observability` | Prometheus samples by source, delivery drops and recorder state |
| Scheduler | `/admin/v1/cluster?view=summary` | Queue pressure, prefill evaluation counters and sampled proposals |
| Engines | `/admin/v1/cluster?view=summary` | Runtime resources by authority, permits, pressure and step telemetry |
| KV memory | `/admin/v1/cluster?view=summary` | Per-rank arenas, pool occupancy, cache credit, physical placement, request frontiers and history partitions |
| Gateway delivery | `/admin/v1/delivery` | Per-tier output rates, time to first token, longest gap, and sample counts from the embedded gateway |
| Chunk cache | `/admin/v1/chunk-cache` | Directory revision, worker lag, available space, hits, and timeouts |
| Operations | `/admin/v1/operations` | In-progress work first, with its origin, target generation, phase, deadline and any blocker |
| KV migrations | `/admin/v1/migrations` | Source instance, target, scanned regions, moves, bytes, average rate and skipped work |
| Events | `/admin/v1/events` | Recent lifecycle events, including failed or blocked operations, by master epoch and sequence |
| Retired nodes | `/admin/v1/retired-nodes` | Pending I/O first, with loss reasons and request and cache impact per instance |

A dedicated preprocessing-only worker node can count as active, while the
master's own embedded preprocessing registration is excluded from cluster node
counts and worker lists and shown separately under Master status on **Nodes and
replicas**. A healthy replica can still be draining. Inspect its role, tier, and
pending changes before counting it as available capacity.

The dashboard uses English labels and a 24-hour clock in the browser's local
time zone. Press Ctrl+K, Cmd+K or `/` to find a view by name or keyword. Use the
arrow keys and Enter to open it. Paste a 32-digit hexadecimal request ID into
that search to inspect its in-memory trace without changing the URL. When focus
is outside a text field, press `R` to refresh now, `P` to pause or resume
updates, and `[` to collapse or expand the sidebar. The theme, sidebar and
polling preferences stay in this browser. A new session without preferences
starts in light mode.

Overview starts with **Traffic and delivery**, including request rates,
throughput, latency, rate groups and gateway outcomes. The worker cards,
Decode preemption, cache hierarchy and fleet capacity follow.
Filter the worker cards with the **All**, role, **Loans** and **Issues** tabs
or search by node name. Sort by current work or GPU KV occupancy.
The cards compare active work with the current admission limit and show load
percentages. Hybrid
cards show physical sequences. GPU and local host percentages show the
highest occupied fraction of one writable KV pool and component kind on
the node. They do not measure GPU utilization or total host memory use.
Select a node or replica for hardware, heartbeat, role changes, cache
membership and the underlying fields. Non-master nodes without replicas remain
available below the cards and in the list.
Select **Active requests on this node** to search by its numeric node ID.
The search includes work where the node handles prefill or decode. Select
a tier in the latency panel to see its recent requests, or select a latency
value to expand its P05–Max quantiles. The bell opens
cluster alerts grouped by **Nodes & replicas**, **KV & scheduler**, and
**Gateway failures**, showing severity, concrete recovery or drain details, and
recent incident causes. The bell badge counts unread or changed alerts for the
current master epoch: opening the drawer marks the currently visible alerts as
read and clears the badge number, and the badge reappears when a new alert
arrives, an existing condition changes state, or additional gateway failures
occur.
Flow shows the logical stages of a split deployment. Moving marks indicate
active sequences on a healthy, available replica at that stage. The lines
do not identify peer connections or individual transfers. List shows all
placements, including hybrid and preprocessing-only nodes. Larger or mixed
fleets can use cards or the list. Pausing, a failed cluster refresh or the
browser's reduced-motion preference stops the moving marks.

**Replica pressure** compares all replicas by role. Open it from the
sidebar or select **Serving replicas** on Overview. Filter by worker,
sort within a role and select a row to inspect its registration. Replicas in
single-replica recovery report **Recovering** or **Quarantined** while
healthy sibling replicas on a **Degraded** but still admitting worker stay
**Healthy** and continue counting toward **Serving replicas**; healthy
replicas only show **Blocked** when host admission itself is unavailable
(such as **Cordoned**, **Paused**, **Suspect**, **Unhealthy**,
**Quarantined**, or active host blockers). Throughput
(`Prefill t/s` and `Decode t/s`) appears immediately after **Active / limit**
for quick comparison with live concurrency. Admission
divides current active work by the effective scheduling limit. Hybrid
rows show active sequences against physical capacity along with both prefill
and decode throughput. Decode rows report aggregate generated decode token
throughput across active sequences (`Decode t/s`), and their active count
includes sequences still finishing from a previous tier. For Prefill, compare
admitted prompt pages against the page limit and check the rate of
submitted prefill token rows. A long prompt can occupy a single sequence.
These counters do not measure GPU compute utilization.

Peak concurrency occupancy and throughput rates use up to one minute of
samples in this tab. Hover for the observed span. Rates require two counter
samples at least one second apart. Restarting a replica, changing its role
or tier, a counter reset or a long sampling gap starts a fresh series.

**Scheduler** compares each tier's base assignments with its serving
replicas. A borrowed decoder keeps its base tier and serves a different
tier. Pending changes contribute no new serving slots before acknowledgment.
The assignment table reports the active limit, original request tiers,
previous-tier sequences, locks and the last change reason. Select a rule
for the [borrowing order and return conditions](../components/qos.md).
Counts across a tier are aggregate observations. Floors and loan limits
apply separately within each compatible scheduling domain.

**KV memory** orders GPU workspaces, local host pools, shared host pools
and storage priorities. Select a level to inspect the downstream pool ID,
membership and writable slots by kind. Filtering by node keeps the full
capacity of each shared pool visible. Use **Registered regions** for that
node's contribution and **Frontier registrations** for separate snapshot
capacity. See [fleet inventory](../reference/admin-api.md#fleet-inventory)
for byte accounting. Older masters can still show pool quotas and members.
**Slot usage** divides occupied slots by writable quota separately for each
kind. A dash indicates zero or unavailable quota. Hover for raw counts or
open the row for details. Sorting uses the highest defined percentage in
each pool. **GPU KV** uses the same calculation for the replica's workspace.

Choose a one-, five- or fifteen-minute chart window and select a legend
entry to hide or restore a series. Sparklines show the latest samples at
independent scales. The KV hit rate divides cumulative credited tokens by
successful prompt tokens. Compare it with physical hits in KV memory.
The latency panel compares the selected TTFT percentile across tiers
using the gateway's own sample window. Select a rate group to inspect its
counters. The `(default)` label represents a null tier.

**Gateway traffic** uses differences between consecutive gateway snapshots
in this tab. Choose up to 1, 5 or 15 minutes on Gateway delivery. The
overview shows up to one minute and the alert drawer uses up to five.
The actual time span can be shorter after opening the page or resuming
polling. A master epoch change, a counter reset or a long sampling gap
starts a new window. At least two samples one second apart are required.
Requests per second divides new gateway starts by elapsed time. Failure
rate divides failures by completions plus failures. Cancellations are shown
separately. Requests that started earlier can finish in this window.
Failure links query retained records since the start of the window and
can include newer requests. Retention and browser clock skew can affect
the matches.

The page requests [cluster summaries](../reference/admin-api.md) and delivery
snapshots every five seconds by default. Nodes and replicas and the topology
detail drawer request full cluster data for engine registrations.
Additional views fetch their own data on demand. Changing views preserves
cluster sampling. Pausing or hiding the page suspends periodic refresh.
The browser keeps up to 15 minutes of cluster history until reload or a
change of master epoch. It timestamps updates on receipt.
A failed refresh leaves the previous data visible with an error indication.
The five-minute anomaly counts sum changes between consecutive samples. When
a counter falls after a restart, the new counter value starts the next interval.

## Investigate a past incident

**History & quality** reads one-minute points from the master, including
events before this tab opened. Select a time range and metric, then inspect
the configuration markers. The request quality table uses its own retained
summary window. Compare delivery coverage with successful stream count.
**Investigate** opens **Incidents by request**, **Scheduling decisions**,
**Rebalances**, **KV transfers**, **Engine steps** or **Configuration changes**.
Select an event to inspect
its fields and associated trace. **Recorder health** separates producer
loss, file/console drops, retention and exporter health. Compare successive
counter values before diagnosing an ongoing outage.

**Cache effectiveness** groups reuse by request class. Prefill MAE is the
mean absolute prediction error over paired observations. The lifetime panel
counts published snapshots, distinct groups with a successful restore,
capacity evictions and victims without a restore. Invalidation and retirement
are separate from capacity eviction. See [diagnostic summaries](observability.md#diagnostic-summaries).

## Follow a request

1. In **Requests**, choose **Active** for live work, **Recent** for completed
   attempts at the HTTP boundary, or **History** for persisted summaries.
   History is available only when the master reports a configured backend.
   The browser issues read-only requests to the master and needs no database
   credentials. A listener without request diagnostics still serves cluster
   and management views.
2. Enter the 32 hexadecimal digits of `X-Request-Id`. **Filter** sends
   exact matches to the master. The **Since** field uses local time and offers
   quick `5m`, `15m` and `1h` presets. For
   active work, select a node or set a minimum stall duration in seconds.
   The server checks stall duration using the last reported progress.
   Displayed ages use the browser clock and can differ with clock skew.
3. **Search rows** filters the current result locally. Each response contains
   up to 200 records. **Older** follows the server cursor. On masters
   without cursors, rows with identical timestamps at a boundary can be skipped.
   **More filters** accepts error categories, node identities and latency bounds.
4. Open a record to inspect the HTTP status, outcome and any error code. A
   stream can fail after a successful HTTP header. Expand **Record fields**
   for all fields supplied by the producer. Timeline offsets start at the
   first observed event. Bars show reported durations where available.
   Clock offsets, sampling, retention and delayed reporting can leave events
   out of order or missing. The drawer requests up to 1,000 events per page.
5. Use **Logs** to search by component, event or level. **Incidents** focuses
   on exceptions. Both offer recent and durable sources and open the same
   timeline when an event carries a request ID. Filter that timeline by
   source, component, event name or error code. The warnings and errors
   filter preserves offsets relative to the first event in the full trace.
   Select a parser or error code to isolate matching events. The phase bar
   uses the observed timestamps for request start, router dispatch, handoff
   readiness and request termination. It is hidden for missing, repeated
   or out-of-order boundaries. Intervals include waiting and transport.

## Follow a node operation

1. Open Operations and search for the operation ID or the node's incarnation.
   Check the state and phase before acting on a deadline. A blocked operation
   may still be waiting for requests or transfers.
2. In KV migrations, match the operation ID. Scanning a region can skip pinned
   pages or data with no eligible target. Confirm the operation outcome even
   when all regions have been scanned. The average rate divides completed bytes
   by elapsed time. A dash indicates an unknown size or unavailable measurement.
3. If the node disappears, use Events and Retired nodes to identify the lost
   instance. A replacement can have the same name. Outstanding I/O can still
   protect reservations on surviving nodes. Follow the
   [release rules](../architecture/fault-tolerance.md) before reusing them.

Tables default to 50 rows per page. Large results offer compact rows and a
page size selector, and visible rows can be exported to CSV locally. Search and
**Needs attention** filter the loaded rows.
On Requests, **Unsuccessful** includes failed, rejected and abandoned
requests. For active requests, **Stalled or silent** filters loaded rows by
visible stall state or last reported progress (using start time if progress is
unavailable) against the configured stall threshold (default 30 s, from
`telemetry.stalled_request_ms`), and **Stalled for (seconds)** filters
server-side by minimum stall duration. In Events,
the filter includes historical incidents that may already have cleared.
The browser starts with the latest journal page and reads changes by epoch and
sequence while the view is open. It holds up to 500 events. A cursor reset or
a backlog beyond that window can leave gaps. Use current snapshots to establish
the latest state and consult the [administration API](../reference/admin-api.md)
for programmatic access.

## Inspect raw data

```sh
./target/debug/keel-deepseek-v41-serve admin status
./target/debug/keel-deepseek-v41-serve admin delivery
./target/debug/keel-deepseek-v41-serve admin chunk-cache
```

Compare [metric windows](../reference/metrics.md) before diagnosing a change in
throughput. If delivery is missing, confirm which process terminates HTTP.
A separate gateway keeps its own observations.

## Build the dashboard

The server embeds [the WebUI assets](../../crates/keel-serving/src/serving/webui)
at build time. After changing the mark, regenerate the logo and favicon blocks
in `index.html` with [fig_logo.py](../../scripts/fig_logo.py). Use `--check` to
detect stale output. Rebuild the serving binary after editing embedded assets.

The React console uses TypeScript, TanStack Query and Table, Lucide, and a
built-in SVG time-series chart. Its checked-in JavaScript and CSS work without
a CDN or Node.js at runtime. Edit the files under `src/`, then regenerate both
assets with Node.js 22 or later.

```sh
cd crates/keel-serving/src/serving/webui
npm ci
npm run build
npm run check
npm test
```

The check verifies types and compares both bundles against a fresh build.
The browser tests use Playwright with local snapshots and the admin content
security policy. Set `CHROMIUM_PATH` to a local Chromium executable if it is
outside `/usr/local/bin` and `/usr/bin`. The integration suite also checks
the embedded assets served by the Rust listener.
