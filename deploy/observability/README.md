# Export Keel observations

Keel serves the [React console and diagnostics](../../docs/operations/monitoring.md)
without these services. Install only the integrations that you need.

- To keep [request history](../../docs/reference/history.md), configure
  ClickHouse on the **master**. The master can create the table, or a DBA can
  provision [the schema](clickhouse.sql).
- Run Prometheus on the same host using
  `prometheus --config.file=prometheus/prometheus.yml` from this directory.
  Change the target to match the private master admin address. Scrape one
  endpoint per cluster to avoid double counting the read-only mirror.
  Review the [example thresholds](prometheus/alerts.yml) against your service
  objectives and configure an Alertmanager route before relying on notifications.
  The low-coverage example uses 50% and 100 completed streams in ten minutes.
  A service dominated by tools can fall below that threshold even with healthy
  execution. Use the request quality table in the embedded console
  ([Monitoring](../../docs/operations/monitoring.md#investigate-a-past-incident))
  to calibrate the alert.
- Import [the dashboard](grafana/keel.json) into Grafana and select the
  Prometheus data source. Group by instance to compare distinct masters.
- To inspect sampled traces locally, run the collector with
  `otelcol --config=otel/collector.yaml` and set
  `otlp_endpoint = "http://127.0.0.1:4318/v1/traces"` under the master's
  `[observability]`. The example uses the debug exporter. Configure your
  own exporter for durable trace storage.

Restrict the listeners to trusted networks. Gateway and node processes need
only their normal master connection. Keep all backend credentials out of
worker configurations.
