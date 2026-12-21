# Tune serving performance

Choose one workload and one objective per comparison. Record prompt and
output lengths, cache hit distribution, image counts, tier mix, arrival
process, and concurrency. Keep model weights, precision, hardware, and
placement fixed while changing one setting.

## Localize the bottleneck

| Observation | Inspect first | Controlled experiment |
| --- | --- | --- |
| High time to first token and a growing prefill queue | Admitted pages, active prompts, CPU preparation, and pin budgets | Separate cold and warm prefixes, then vary the prefill chunk limit |
| Long output gaps under prompt bursts | Decode concurrency and shared hybrid step budget | Hold arrival rate fixed and reduce per-replica prefill work |
| Prompt finishes but decoding waits | Unbound prefills, decode queue, handoff tickets, and transfer time | Compare local hybrid continuation with a compatible split pair |
| Good aggregate throughput but poor individual rates | Per-tier delivery samples and degraded admissions | Sweep decode concurrency at fixed prompt and context lengths |
| CPU usage rises while throughput stays flat | Event-loop spin, runnable workers, and transport affinity | Compare pinned and unpinned runs with identical CPU allocations |

Measure [gateway delivery](../reference/metrics.md) alongside queueing,
failures, and completed work. A run that rejects long requests can show lower
latency while serving less demand.

## Size the execution path

Check per-rank KV arena capacity (`nodes[].replicas[].arenas[].capacity_bytes`)
or the role template's `available_kv_bytes`, free KV slots, and active
sequences together.
The most constrained rank bounds usable capacity. Account separately for
device workspaces, draft layers, image processing, and auxiliary host
staging. A larger batch can increase both workspace demand and time between
decode opportunities.

Compare fixed draft widths with regular decode under the same sampling and
traffic conditions. Include draft and verification time, accepted output,
and peak memory. Inspect the [reported captures](../protocols/capability-negotiation.md)
before attributing a gain to graph replay.

## Validate placement decisions

Use the [offline simulator](../concepts/quality-of-service.md) to examine
queue limits and borrowing. Then measure model cost inputs on the target
hardware. A [component benchmark](../development/benchmarking.md) can isolate
transfer latency or wake-up costs. Repeat the full request workload to establish
the effect on users.
