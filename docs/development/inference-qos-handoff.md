# Inference and QoS integration handoff

This checklist is for the maintainer integrating the Keel host and the external
Python engine. The host changes use the existing [IPC](../protocols/engine-ipc.md)
and [capabilities](../protocols/capability-negotiation.md). They require no new
message, feature flag or protocol version. The items below describe joint
validation and any backend work that validation uncovers.

## Verify candidate width and execution

The [shared width calculation](../../crates/keel-scheduling/src/speculative.rs)
determines the width for a **new** draft from the candidate count, configured
schedule, verification row budget and engine width limit. The host may further
restrict the actual member count for graph buckets and readiness. The router
only has the occupancy estimate. A capacity profile must be calibrated using
the same execution policy and the actual width distribution.

For a verification budget of 1,024 rows, an engine limit of at least four
draft tokens, and enough ready slots, check these cases in a single group.

| Configuration | Candidate count | Expected behavior before graph bucket selection |
| --- | ---: | --- |
| Fixed width 4 | 256 | Draft at most 204 members at width 4 |
| Adaptive `[[256, 4]]` | 204 | Draft 204 at width 4 |
| Adaptive `[[256, 4]]` | 205 or 256 | Draft at width 3 |
| Adaptive `[[256, 4]]` | 257 | Ordinary Decode |
| Adaptive `[[384, 2]]` | 342 | Draft at width 1 |

1. Confirm the engine advertises the intersection of executable modes, limits
   and prepared shapes across tensor-parallel ranks. Validate at TP4 and TP8
   where supported. Compare graph replay and eager execution on the same
   sequence and sampling settings. Record the actual draft and verify widths,
   real and padded members, and execution mode per ticket.
2. Check graph coverage for widths introduced by the row limit. The launcher's
   speculative-width precapture setting defaults to the configured positive
   widths. A clamped intermediate width can require another graph or a safe
   eager path. Determine whether to capture such variants based on measured
   use, memory cost and the engine's supported variants. Preserve any explicit
   operator setting.
3. Verify using the width held by the draft buffer even if the next candidate
   count crosses a threshold. Include delayed completions, lookahead on and off,
   mixed pending widths, host-dependent auxiliary lookups, and independent
   media work. Check that the remaining Verify members and new arrivals make
   progress.
4. Exercise zero, partial and full acceptance, a final correction, a short
   output limit, stop, cancellation, retry and slot reuse. Compare emitted
   tokens, absolute committed position and generation counters. Check that a
   stale epoch cannot publish output or influence the next epoch's sample.
   Keep the prefill boundary tied to physical KV protection. Response-only
   cache accounting must leave the engine input, replay boundary and scheduling
   decisions unchanged.

## Validate performance signals separately

Follow [host timing](../components/engine.md#performance-feedback). Capture
the following for a fixed workload and again with long prefills and media work
interleaved. Include ordinary Decode, speculative rounds, P/D handoff and
local Hybrid continuation.

| Signal | Measurement |
| --- | --- |
| Device service | Per-rank Draft, Verify, Decode and Mixed execution duration with GPU events, plus overlap |
| Host step | Submission to observed completion of Decode or Verify, divided by returned tokens per member |
| Host generation | Successive nonempty output completions for the same stream and epoch, with actual token counts |
| Gateway delivery | Time to first token and inter-token gaps at successful socket writes |

Compare rates on equivalent, warmed windows. Record the context distribution,
active members, selected width, accepted proposals, output tokens and the
number of sampled streams. Engine completion notifications may be drained
together. This can compress observed host gaps. A sequence with fewer than
two local output events has no interval. Exclude it from the host mean.
Keep transport and parser delay visible separately.

If per-ticket device timings or graph variant identity must cross IPC, agree
on field semantics, precision, missing samples, clock domains, rank aggregation
and bounded record size before adding an extension. Update the Rust codec,
C header, Python peer, engine mock, protocol documentation and malformed-record
tests together. Run host dry runs first. Record hardware, engine revision,
representative shapes and raw timing distributions for the hardware pass.

## Calibrate work across replicas

Each submitted Prefill row span is priced with `PrefillCost::work_ns(start, rows)`
(base nanoseconds per row plus a context-dependent term) and accumulated into
`GroupUsage.submitted_ns`, which the router forwards per heartbeat as a delta to
`PrefillPolicy::on_prefill_service`. To support measured compute fairness, first
agree on attribution for overlapping media, Mixed, Draft and Verify work.
Preserve separate counters for submitted rows, device work and elapsed stream
time. Include a worker incarnation and a monotonic sample sequence if counters
can reset without re-registration. Compare per-group totals against a replay
with cancellation, retry and role changes. Keep billing identity, history hits
and reported cache discounts out of these inputs.
