# Troubleshooting

Capture the `X-Request-Id` response header. Use
[request diagnostics](observability.md) to look up a live or completed
exchange. Check both the committed HTTP status and the final delivery
outcome before deciding whether to retry.

Use a small text-only request to isolate the failing stage. Record the model,
tier, node, replica generation, and error code. Keep prompt contents and
credentials out of diagnostic logs.

For long silences, compare `output_tail_us`, inter-write gaps and engine
progress. An [SSE keepalive](../reference/http-api.md) confirms transport
activity only.

## The port responds but generation returns 503

1. Check `/ready` on the **gateway**. Both the master and gateway have a
   `/health` endpoint that can succeed before a route exists.
2. Run `keel-deepseek-v41-serve admin status` against the master. Find the intended
   model, a preprocessing worker, prefill capacity, and a healthy decoder
   for the selected tier. A node in `Starting` can still be loading.
3. Check the gateway's process name, unique gateway ID, router endpoint,
   and advertised address. Verify return connectivity from the serving node.
4. For a ready gateway, inspect queue occupancy, tier quotas, and request
   size. See [HTTP errors](../reference/http-api.md) and [QoS](../concepts/quality-of-service.md).

## The node registers without a usable replica

Check the node name against the master's exact overrides, then role hint,
labels, and available templates. Verify that the device inventory covers all
replica groups. Check the node's interpreter and checkpoint paths and any
required auxiliary host socket. If startup stops
at the IPC handshake, compare [capabilities](../protocols/capability-negotiation.md)
across ranks and inspect the engine's first error.

## Local requests work but a handoff stalls

Compare the prefix and handoff tags, rank count, page size, and part geometry.
Check both nodes' advertised transport addresses and RDMA availability. A Link
heartbeat proves control connectivity only. Inspect the pending lease and
transfer state before attempting [recovery](../architecture/fault-tolerance.md).

## Host frontier retention and rollback

1. **Startup rejects a frontier budget**: Check the role's TP width and the
   model adapter's reported Frontier Group size. Any nonzero
   `host_local_frontier_bytes` or `host_pool_frontier_bytes` below one full
   group fails validation on non-mock deployments.
2. **Low frontier hit rate or high skipped saves**: Inspect `frontier_metrics`
   in `GET /admin/v1/cluster` ([metrics](../reference/metrics.md#request-frontiers-frontier_metrics)).
   Distinguish `skipped_saves_capacity_exhausted` (host frontier pools are full
   or pinned; increase the host frontier budget), `skipped_saves_backpressure`
   (private handoff workspace slots are exhausted under concurrent captures;
   check `handoff_slots` and transfer concurrency), `skipped_saves_disabled`
   (frontier retention disabled or no eligible pool), and
   `skipped_saves_canonical_conflict` (unconfirmed seal or lost first-writer
   race). `skipped_saves_no_staging` and `skipped_saves_trim_mismatch` are
   reserved for external adapters and remain `0` in the built-in serving path.
   Confirm `nodes[].replicas[].retained_checkpoints` stays `0` on GPU replicas
   when host frontier pools are active.
3. **Optional load failures**: Nonzero `optional_load_failures_recovered`
   indicates a host frontier or tail read failed and fell back cleanly to
   surviving full pages (`K = R`) without failing the request. Check peer
   transport logs and `frontier_metrics.mandatory_pd_in_flight` vs
   `frontier_metrics.optional_frontier_in_flight` to confirm mandatory P/D
   handoffs remain healthy and unstarved.
4. **Clean rollback**: Set `host_local_frontier_bytes = 0` and
   `host_pool_frontier_bytes = 0` (or disable frontier admissions) to stop new
   host frontier allocations while letting active readers drain, discarding
   incompatible groups, keeping page domains isolated, and allowing in-flight
   same-request P/D handoffs to complete on their negotiated format.

## A delivery rate is missing

A master without an embedded gateway returns 404 for delivery. For a gateway
with completed streams, examine `unaligned_streams` and
`insufficient_span_streams`. A single visible frame has no measurable
first-to-last interval. Check the rolling [sample window](../reference/metrics.md)
before treating a null percentile as a monitoring failure.
