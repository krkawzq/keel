# Telemetry forwarding

The master owns request history and its storage interface. Other serving
processes forward sanitized observation records over their existing
[Link](../components/link.md) connection to the router peer. They need no
database client, endpoint, credentials or query service. Embedded components
publish locally to the same recorder. The telemetry collector never forwards
its input back to the Link.

## Endpoints and identity

[keel-telemetry](../../crates/keel-telemetry/src/lib.rs) reserves two endpoint
names, `keel.telemetry.exporter` on each forwarding process and
`keel.telemetry.collector` on the master. The destination uses the router's
peer handle, so the master can have any configured process name. Each
telemetry guard owns one non-spinning mailbox consumer. The serving runtime
continues to drive the Link. Keep the guard alive through observation writer
shutdown and allow the Link to make progress during a drain.

Only remote deliveries from the exporter endpoint can enter the collector.
Each record's `source` must match its Link peer name. The collector discards
batches superseded by a replacement session. Receipts target the exact
session that sent each batch. The exporter checks the source, session and
batch ID before applying a receipt. These checks assume a trusted cluster
network. Restrict Link access to trusted processes.

## Managed worker handoff

Managed nodes install one shared `keel_telemetry::CollectorRoute` at startup.
The node agent invokes the callback registered via `with_router_change` only
after accepting an [activation](master-migration.md). Prepare, seal and abort leave the
collector unchanged. The callback redirects the existing exporter without
restarting the writer or replacing its queue. Every unsent batch resolves
the current peer and session on each retry. A batch already admitted to
the old session stays there. If the route changes before the exporter
processes its receipt, delivery is unconfirmed and the exporter skips the
receipt's tuning. This also applies if another handoff returns to the same
peer with its original session. New receipts supply the successor's tuning.

The agent cancels automatic redial of the former router. Existing gateway
streams keep using the established Link session until they finish or the
connection fails. Each new workload receives the active endpoint through
`WorkloadContext::router_addr` when starting its preprocessing worker.

## Delivery

The observation writer serializes up to 32 records per batch as newline-
delimited JSON in a postcard byte string, with a 64 KiB payload limit.
Records carry a process instance, sequence, and source timestamp in
microseconds. Request events can include the global hexadecimal request
ID and the decimal router request ID. Fields are scalar values. Invalid or
oversized local records are skipped individually. The master rejects a batch
if any received record fails validation. The master routes
`telemetry.metrics` records to its metrics registry and ordinary events to
its observation history.

| Link message | Fields | Meaning |
| --- | --- | --- |
| `telemetry.batch` | Batch ID, byte string | One ordered group of observations |
| `telemetry.receipt` | Batch ID, accepted flag, optional tuning and expiry | Master recorder admission and current temporary overrides |

Both messages use normal priority. The receipt confirms admission to the
master's recorder queue. Durable writes proceed separately. The optional
override includes an absolute Unix microsecond expiry, so repeated replies
do not prolong a temporary setting. A receipt without an override clears it.
The master also supplies its configured sampling ratio when no temporary
ratio is active. New settings propagate on the next exchange, including
periodic metrics traffic. Before the first receipt a worker uses local
settings. Use matching ratios on startup for consistent initial sampling.

The exporter queues up to 64 batches. Producers use a nonblocking enqueue.
The sender can coalesce small submissions and waits for one receipt at a
time. Before local Link admission it retries transient pressure and missing
sessions for up to two seconds from enqueue. After admission it waits up to
500 ms for a receipt. A lost session or receipt leaves delivery uncertain.
The sender proceeds without replay to avoid duplicating request counters.
The guard allows a 100 ms drain window on shutdown. Missing observations
are possible during overload, shutdown and failures.

## Recorder admission under load

The recorder uses one FIFO to preserve binding and event order. Producers
reserve space atomically by record count. A remote batch enters as a unit,
with the highest priority of its records.

| Traffic | Maximum resulting depth as a share of `queue_capacity` |
| --- | --- |
| Ordinary local events | 75% |
| Bindings, other gateway `request.*` events, local warnings and errors, other remote batches | 87.5% |
| Gateway terminal summaries, audit events and flush commands | 100% |

A rejected offer increments the recorder's dropped count by its record
count. A remote rejection also returns a negative receipt. The last eighth
protects terminal and audit traffic during a warning storm. Even these
records can be lost at capacity. The [history writer](../reference/history.md)
has an independent queue. When no batch slot is available, the collector
counts and drops the remaining records of that submission without copying
them or waiting for the backend.

For incident replay the indexed recorder looks up the latest 64 matching
unsampled details among the last 2,048 retained events. It removes promoted
records from the replay index and returns them in insertion order.

The master publishes a worker's metric snapshot only after receiving all
parts in order, with consecutive sequence numbers, a consistent part count
and the same process instance. Scrapes read immutable completed snapshots.
An incomplete update from the same instance leaves the last publication
visible until its 30-second expiry. A new instance's first part clears the
previous publication.

## Diagnose gaps

Read these counters by process on the master's `/metrics` endpoint. If the
forwarding connection itself fails, the master's copy of worker counters
can be stale or missing until a fresh metrics batch arrives.

| Counter suffix after `keel_telemetry_` | Unit and meaning |
| --- | --- |
| `acknowledged_total` | Records confirmed by the collector |
| `unconfirmed_total` | Records admitted by Link without a matching receipt |
| `rejected_total` | Records in batches the collector declined |
| `dropped_total` | Records dropped by the bounded exporter queue, expiry or shutdown |
| `oversized_total`, `invalid_records_total` | Individual records rejected by the exporter |
| `send_failures_total` | Records with a terminal Link admission failure |
| `received_total`, `overflow_total` | Records accepted or declined by the master recorder |
| `invalid_batches_total`, `stale_batches_total` | Batches failing validation or superseded by reconnection |
| `receipt_failures_total` | Master receipt sends that failed local admission |
| `worker_panics_total` | Telemetry threads that panicked, counted when joined |

A rejected batch can increment counters at both ends. Use each side's view
independently. Check the master recorder and storage counters separately
when a confirmed event is missing from history.
