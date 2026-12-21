# Durable request history

The serving master owns both the writer and the reader. Gateways, preprocessing
workers, compute nodes and replicas send observations to the master. Keep
database access and credentials on the master. Each master should use its own
table and spool directory. Local live diagnostics work without a database.

## Configure ClickHouse

Add these tables to the **master** configuration. Including
`[observability.clickhouse]` selects the built-in ClickHouse backend in the
custom serving framework. Omitting that table leaves persistence disabled.
The example uses local HTTP with the default ClickHouse user. For a remote
database use HTTPS and configure `password_env` with the name of an environment
variable available to the master.

```toml
[observability.clickhouse]
endpoint = "http://127.0.0.1:8123"
database = "default"
table = "keel_events"
user = "default"
password_env = ""
timeout_ms = 3000
create_table = true
request_days = 90
trace_days = 7
incident_days = 90
log_days = 30
audit_days = 180

[observability.history]
batch_size = 1024
flush_ms = 500
queue_batches = 32
query_capacity = 16
# spool_dir = "/var/lib/keel/history"
spool_bytes = 1073741824
```

The database must already exist. The writer or reader creates the table on
first use when `create_table` is enabled. To run with only INSERT and SELECT
permissions, provision the [schema](../../deploy/observability/clickhouse.sql)
first and set `create_table = false`. Adjust the database and table names in
the DDL to match. Use only ASCII letters, digits and underscores in these names.
The endpoint must be an HTTP or HTTPS origin with no path, credentials, query
or fragment. The client uses Basic authentication, disables redirects and
ignores proxy environment variables. Restrict the management listener to
trusted callers.

## Data model

A single append-only event table accepts a batch of different event kinds
in one insert. Dedicated columns support filtering and latency analysis.
The `payload` column holds the complete sanitized JSON record. Each record
carries its own expiration time. Retention is evaluated in the following
order at insertion, using the original event time.

| Class | Selection | Default |
| --- | --- | --- |
| Audit | Audit marker | 180 days |
| Incident | Warning, error, incident or slow flag | 90 days |
| Request summary | Gateway terminal event | 90 days |
| System log | No request ID | 30 days |
| Trace | Other request events | 7 days |

Allowed retention is 1 to 3,650 days. Admin queries filter out expired rows
even before ClickHouse TTL merges reclaim storage. A terminal summary can
outlive detailed scheduling and execution events.

Retries may submit a batch more than once if the connection fails after an
insert. The table uses ReplacingMergeTree. The sort key covers event time,
sequence, process instance, source, request ID and event kind. Admin reads
use `FINAL` to collapse duplicates before merges. `written` counts acknowledged
records and may differ from the number of distinct visible rows.

## Read historical requests

Use the master's [admin API](admin-api.md) with `source=history` to select
persistent data explicitly. The default source is in-process memory.
The built-in backend implements [cursor pagination and field filters](admin-api.md#request-evidence-and-reports)
on the existing JSON payload. No table migration is needed. Use a time bound
for these queries because arbitrary payload fields have no dedicated index.
Late observations remain separate events in the historical trace.
Historical request lists contain completed summaries, including failures
and rejections. Live queries and their node and stalled filters require
memory.

```sh
admin=http://127.0.0.1:19080
curl "$admin/admin/v1/requests?source=history&limit=50"
curl "$admin/admin/v1/requests/$REQUEST_ID?source=history"
curl "$admin/admin/v1/incidents?source=history&limit=20"
curl "$admin/admin/v1/observability"
```

For long histories use `since_us` (inclusive) and `before_us` (exclusive)
to restrict the search to a UTC time interval in Unix microseconds. Summary
lists return newest first. Request detail returns oldest first. A truncated
page omits records beyond its limit. Narrow the window or add exact filters
to inspect missing detail. To diagnose a failed read, inspect the history
counters on the master. A failed historical query never substitutes in-memory
results.

## Delivery and recovery

The event collector uses a nonblocking queue to submit sanitized records.
An independent writer flushes by record count or time, with an additional
estimated batch budget of 2 MiB. Large HTTP batches use gzip. A separate
reader runs bounded queries. Keel rejects reads waiting in the queue for
three seconds or longer. The configured database timeout applies separately
to each HTTP operation.

| Setting | Range and scope |
| --- | --- |
| `batch_size` | 1–8192 records per insert |
| `flush_ms` | 1–60000 ms between scheduled flushes |
| `queue_batches` | 1–1024 pending collector submissions and an additional 64 MiB estimated heap limit |
| `query_capacity` | 1–256 queued queries. Each query can return up to 1000 events or 16 MiB |
| `timeout_ms` | 1–60000 ms per ClickHouse HTTP call |
| `spool_bytes` | Maximum stored packet bytes. Must be positive with a spool directory |

Without a spool the writer keeps one failed batch in memory for retry.
Additional batches are dropped while that batch remains pending. With a
spool, failed batches and following records are queued on disk. A new
master can replay those records after a restart. Use a dedicated private
directory owned by the master user with mode 0700 on a filesystem supporting
exclusive locks, sync and atomic rename. The directory is locked to a single
writer and bound to a destination. A change of backend, table or endpoint
requires a separate directory. Keep the old directory until the original
destination has recovered and its backlog has drained.

Each spool packet has a checksum. Corrupt packets are quarantined with a
`.bad` suffix and count against both the byte budget and a limit of 16384
packets. Inspect and move quarantined packets with the master stopped.
Replay proceeds in order, with exponential backoff from 250 ms to 30 s.
When the spool or queue fills, newer records can be dropped. Shutdown can
leave queued packets for the next master. The system waits up to four
seconds for history workers. A process crash can lose records still in
memory. This pipeline provides best-effort diagnostics.

The `history` object in `GET /admin/v1/observability` reports worker liveness,
queued and spooled bytes, writes, drops, database errors, last failure
categories, read rejections and the time of the last successful insert.
Monitor rising `dropped`, `write_errors`, `read_errors`, `read_rejections`,
`spool_errors` and sustained `pending_disk_bytes` independently.

## Other backends

Override `Deployment::history_backend` on the master and return an
`Arc<dyn keel_history::Backend>`. Implement `destination` with a stable
credential-free identity. The independent reader and writer can call
`query` and `insert` concurrently. Bound I/O, tolerate replay, return safe
`BackendError` categories and apply the same filter, ordering and retention
semantics used by the [reference implementation](../../crates/keel-history/src/clickhouse.rs).
The built-in queue and spool work with any such implementation.

The integration test creates a uniquely named table in a disposable
ClickHouse server. Run it only on an isolated test instance.

```sh
KEEL_TEST_CLICKHOUSE=http://127.0.0.1:8123 \
  cargo test --locked -p keel-history --test history clickhouse_live -- --ignored
```
