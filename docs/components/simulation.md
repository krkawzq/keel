# Offline simulation and Router replay

Use [keel-sim](../../crates/keel-sim/src/lib.rs) to compare scheduling settings
on a repeatable stream of token counts, or to exercise real Router state
transitions with synthetic completions. Both modes run on CPUs.

| Question | Interface | Inputs and outputs |
| --- | --- | --- |
| How do shares, replicas and queue limits affect latency? | `Scenario::run` | Traffic, worker profiles and synthetic costs produce virtual microsecond timings and per-tier counts. |
| Can physical leases drain after cancellation or Prefill loss? | `replay::run` | An isolated Router and preprocessed jobs produce event rounds, admission counts and peak pool usage. |
| How do I generate arrivals or collect percentiles in another driver? | `Arrivals`, `Metrics` | Disable default features for just the workload and statistics library. |

## Run from the workspace root

```sh
cargo run --locked --release -p keel-sim --example deepseek_v41 -- crates/keel-sim/examples/burst.toml
cargo run --locked --release -p keel-sim --example deepseek_v41 -- crates/keel-sim/examples/shared-pool.toml
cargo run --locked --release -p keel-sim --example router_replay
```

The `deepseek_v41` example reads a TOML scenario file and prints its report
as JSON; `router_replay` prints JSON directly.
It requires no checkpoint. The [burst](../../crates/keel-sim/examples/burst.toml)
and [shared pool](../../crates/keel-sim/examples/shared-pool.toml) examples
exercise borrowing, return and congestion under different service targets.
Their cost coefficients are illustrative. Use `KEEL_CUDA_NO_KERNELS=1`
for a host-only build as described in the [build guide](../development/building.md).

## Define a scenario

This example gives the second Prefill worker a different device and cost.
Replica IDs start at zero, with Prefill workers first, followed by
`decode_tiers` in declaration order. The physical layouts are assumed
compatible within the pool.

```toml
duration_us = 1000000
page_tokens = 64
batch_tokens = 4096
max_seqs = 16
prefill_replicas = 2
decode_tiers = ["text"]
max_prefill_queue_requests = 512
max_prefill_queue_bytes = 16777216
queue_timeout_us = 150000

[[worker_profiles]]
replica = 1
device = "accelerated"
tp = 2
batch_tokens = 8192

[[cost.profiles]]
device = "accelerated"
role = "Prefill"
profile = { prefill_ns_per_token = 5000 }

[[qos.groups]]
tier = "text"
prefill.share = 1
decode.preempt_batch = 8
max_queue_wait_ms = 200

[[streams]]
tier = "text"
at_us = 0
interval_us = 1000
count = 64
prompt = 2048
cached = 1536
output = 16
```

- Each stream generates `count` requests, starting at `at_us`. Zero interval
  produces a burst. Ties follow declaration order. The lazy arrival iterator
  uses one cursor per stream. `workload` materializes the same order in a vector.
- Supply the physical prefix in whole pages as `cached`. The final prompt
  token still runs to produce logits. Logical billing history is outside this model.
- `tp`, `pp`, `dcp`, `axes`, `device`, `engine`, `batch_tokens` and `max_seqs`
  at the root provide defaults. A worker profile may override these and its
  node name. Named axes override individual entries. A role change retains
  worker identity and uses the new role's [cost profile](qos.md#calibration-and-replay).
- The two global queue limits are optional. The count and byte reservations
  and ceilings in each group's `queue` table apply at arrival. A queued
  prompt costs four bytes per token and sixteen bytes per full physical page
  key. This approximation excludes metadata, pinning and media. Use replay
  for real byte accounting, physical pins and page allocation.
- `queue_timeout_us` restarts at the Decode queue. It defaults to the Router
  stage timeout of 120 seconds. Zero disables it. `max_queue_wait_ms` is
  cumulative across both queues and excludes active execution. The earlier
  deadline wins. Expiry precedes new admissions at the same timestamp.
- Arrivals must precede `duration_us`. Completions at that exact time count.
  The model records a first token when a decoder accepts a handoff.
  Single-token requests release their opening immediately. Decode steps
  advance each running stream by one token.

The simulator uses the same request cost curve, group shares and
[window allocator](../concepts/quality-of-service.md#rolling-cost-windows).
An optional `[prefill]` table accepts the [shared settings](../reference/configuration.md#prefill-cost-policy).
Its virtual workers have no device calibration, page transfers or Late geometry.
Use Router replay for physical lease and placement decisions.

## Embed a simulation

Deserialize [Scenario](../../crates/keel-sim/src/simulation.rs) with the
application's preferred Serde format. `scenario.run()?` creates a fresh
planner and returns a typed `SimulationReport`. For a custom experiment,
call `scenario.simulation()?`, install `with_cost_model`,
`with_capacity_model` or `with_rebalance_policy`, and call `run()?`.
The caller owns any mutable state captured by a custom model.

The virtual driver shares the [QoS](qos.md) ranking, handoff window,
running quotas, service ledger, chunk allocator, cost estimator and capacity
planner. It schedules a single model on dedicated Prefill and Decode
replicas in worker order. It does not simulate the live topology search,
KV transfer time, HTTP backpressure, speculative acceptance or hardware
execution. Speculative widths can change which capacity profiles apply.
The planner samples periodically and on grace and role deadlines. Role
changes wait for running work to drain. A free worker acknowledges a
change on the next virtual microsecond.

## Read the report

The global and per-tier counts satisfy
`requests = finished + rejected + expired + unfinished`. Per tier, sum
`expired_prefill` and `expired_decode` for expirations. `queue_timeouts`
gives the same totals by tier. `role_changes` records effective transitions.

| Metric | Population |
| --- | --- |
| `ttft_us_p50`, `ttft_us_p99` | Arrival to first token, counted by `ttft_samples` |
| `tpot_us_p50`, `tpot_us_p99` | Individual gaps between subsequent tokens, counted by `tpot_samples` |
| `queue_wait_us_p50`, `queue_wait_us_p99` | Cumulative wait for jobs reaching their first token |
| `latency_us_p50`, `latency_us_p99` | Arrival to final token for finished requests |
| `prefill_tokens`, `output_tokens` | Completed Prefill rows and emitted tokens, including partial work |
| `queue_peak`, `parked_handoff_peak` | Peak combined queue depth and peak queued handoffs beyond Decode openings |

Percentiles use exact nearest ranks. Empty populations are JSON null.
Compare counts and percentiles together because a shorter horizon or more
timeouts can remove slow samples.

## Replay the Router

[replay::run](../../crates/keel-sim/src/replay.rs) consumes a freshly
configured Router with registered replicas, a collection of unique text
jobs and a `ReplayConfig`. Set `cancel` for pre-dispatch cancellations,
`lose_first_prefiller` to inject node loss, and `max_rounds` to bound replay.
[The example](../../crates/keel-sim/examples/router_replay.rs) builds mock
registrations and exercises constrained page pools.

The driver uses actual Router admission, placement, cancellation and lease
handling. It synthesizes successful copies, sealing, handoff and completion
events. Generation completes after `max_new_tokens` logical rounds. Use a
fresh isolated Router and disable wall-time liveness checks for repeatable
experiments. Unsupported actions return an error. A partial report at the
round limit retains unfinished requests. Round counts describe event order
and cannot establish device throughput or network latency.
