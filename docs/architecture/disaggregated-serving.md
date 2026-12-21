# Disaggregated serving

A prefill replica (P) processes the prompt and samples the first output token. A decode replica (D)
continues generation. They can run in different processes or on the same node. Keel has two transfer
paths. The choice depends on whether the router can bind D before P finishes.

| Path | When D acquires its lease | Who initiates the transfer |
| --- | --- | --- |
| Early binding | While P is processing the prompt | P pushes the authorized ranges to D. |
| Queued handoff | After P finishes | D pulls the required data from the source. |
| Local hybrid continuation | At prefill admission, using the same lease | No cross-replica transfer. |

The router owns both leases during a transfer. Nodes exchange data through the transport fabric.
Control messages describe the locations, authorization, first token, and usage needed to resume a
request.

## Early binding

A prepared decoder has no authority to publish output. If parser construction
fails while its prefix is loading, the node retires the tentative stream and
settles the lease through the router after its reads drain. The router can
still redirect a prompt whose producer has confirmed release. Without a
compatible alternative decoder it preserves the original reservation.

The worker estimates remaining work from local progress and chunk limits. A lead trigger reports the P
lease, readable full pages, and estimated steps remaining. The estimate can change between reports.
During a load the worker may have no readable pages yet.

Before reserving a new decoder, the router endpoint processes the messages
already queued when it receives the lead, even across receive budgets. A
matching completion or cancellation can then supersede the lead without
creating a decoder lease. Repeated reports update the progress estimate
but keep the first queue boundary so new traffic cannot postpone selection
indefinitely. An existing binding can still extend its transfer immediately.

For a positive transfer lead, the step policy uses `max(transfer_lead_steps, 1)`
below 64 Ki tokens, and for prompts of at least 64 Ki tokens widens the window
to `max(transfer_lead_steps, clamp(prompt_tokens / 16384 - 1, 2, 16))` so each
sealed 16 Ki-token chunk streams over RDMA once a decode replica has an
available handoff slot. Selection uses the larger of its configured lead and
that effective transfer lead. The worker receives the selection threshold at
admission unless the request already has an explicit trigger. A zero transfer
lead disables early copies. Setting both leads to zero uses queued handoff. The
standalone `LeadStepHandoffPolicy::default()` starts from 1 and 1. The serving
configuration supplies 2 and 1 explicitly.

```mermaid
sequenceDiagram
    participant P as Prefill
    participant R as Router
    participant D as Decode
    P->>R: PREFILL_LEAD_TRIGGER
    R->>D: PREPARE_DECODE
    R->>P: BIND_DECODE_TARGET
    P->>D: Copy authorized full pages
    P->>D: Copy remaining data and state
    P->>D: HANDOFF_COMMIT
    P->>R: PREFILL_HANDOFF_SENT
    D->>D: Complete prefix dependencies and any local stripe fanout
    D->>R: Confirm activation for receipt-aware handoff
    D->>R: FINISH_LEASE
```

The router reserves D and identifies pages D can reuse or gather independently. It authorizes P to copy
specific ranges. P rechecks the readable range and can receive incremental bindings as more pages
become available. For striped replicated pushes, P slices pre-transfer ranges into 256-page waves
and sends a direct `PRE_TRANSFER_WAVE_DONE` notification to D as each wave completes so D can start
local NVLink fanout asynchronously at `Priority::Normal` (capped by `CudaConfig::max_ctas`). The final
transfer includes the remaining prompt data and required handoff state; on `HANDOFF_COMMIT`, D fans
out only the remaining unfanned pages at `Priority::Expedited` and waits for all in-flight wave
fanouts before activation. D ignores empty or reversed wave ranges and hints
spanning more than 256 pages before allocating the page list. The commit
covers any missing notifications.

P sends the commit directly to D. For a cross-process handoff or a failed local send, P also attaches
the successful commit to its report to the router. The router can relay it until D confirms activation.
D matches the request, destination replica and decode lease, and ignores duplicates. It starts generation
only after a successful commit, completion of its own prefix loads and shared load dependencies,
and completion of any [local stripe fanout](kv-cache.md#striped-push).
A failed or cancelled local copy blocks activation. The destination lease remains
protected until the physical operation drains or the transport is fenced.
See [handoff transfer deadlines](../components/node.md#handoff-transfer-deadlines).

The router validates both leases on `PREFILL_HANDOFF_SENT`. A matching report ends P's write to D
even if the activation report is still in flight. For a receipt-aware decoder, the router joins the
producer and activation manifests before establishing prefix ownership on D and applying buffered
decode seals and frontier reports. A direct activation supersedes a queued relay.

The first producer, activation or clean decoder finish report starts a 60-second window for the
missing handoff receipts. Duplicate reports do not extend the window. The timer covers neither
prompt computation before the first report nor generation after the join. A timeout or contradictory
manifest fails the request without replay. Cancellation keeps the leases needed by outstanding
readers and writers until their individual acknowledgments or transport fences arrive.

### Recalling a reservation during a role change

A decoder changing to Prefill can release an early binding before the
producer finishes its prompt. The router asks the producer to stop writing
to that decoder. Only an uncommitted producer can confirm a release. It
first waits for outstanding prefix pushes to complete successfully, then
finishes the original prompt using the queued handoff path. The decoder
retains its allocation until its own preparation has retired. Existing
direct commits and final pushes complete under their original owners.
See the [control messages](../protocols/control-plane.md#execution-messages).

## Queued handoff

If P finishes before a binding takes effect, it sends `PREFILL_DONE`. The router removes the prefill
scheduling charge and places the job in the decode queue for its tier. P's lease still protects the
handoff data. If a late binding left a decoder preparing for the request, the router retires that
allocation before dispatching the request again.

The router samples each tier in FIFO order, rotating across tiers. It offers
[DecodePolicy](../../crates/keel-router/src/policy.rs) a window of handoffs
bounded by the poll's remaining candidate budget and a hard limit of 32.
The default window is one. Only per-tier sweep cursors survive a yield. Each
window recomputes compatibility and free slots and rechecks cancellations,
in-flight copies, and headroom.

The QoS policy considers up to 16 requests together. It gives precedence to
the earliest queue deadline, then the longest cumulative wait. It ranks the
available sequence slots by KV pressure, overdue work, context regime,
projected service cost, load and prefix locality. [Borrowed decoders](../components/qos.md#move-timing-and-capacity)
use the same ranking. A later request can move an earlier
one to another eligible slot if both can proceed. For example, if only one
decoder fits a long prompt, a shorter prompt can use a second decoder even
when the first is faster. Physical sequence limits and policy limits both
constrain the match. The first pass budgets KV for the largest viable request
on each replica. A second pass uses headroom left by smaller assignments. The router checks each placement again when acquiring
its lease. Prefix history and billing identity play no part in matching.

KV demand includes the initial Decode page reserve even on a full prefix
hit. A state-only decoder needs one slot. After 500 ms in the handoff queue,
a request with no immediately fitting edge can try live allocation before
lower-ranked matches take the last seat. Each decoder gets at most one such
attempt per window and only before its first match. If allocation fails,
the router requests reclaim and still tries the matched requests. If it
succeeds, the live capacity check prevents double allocation.

A waiting job can occupy one of three locations.

| Location | Protected data |
| --- | --- |
| `OnPrefillGpu` | P's workspace lease protects the tail and private state. |
| `Offloading` | A transfer ticket protects both the source lease and the host staging grant. |
| `OffloadedToHost` | The staging grant protects the transferred data. A pin protects sealed prefix pages. |

The baseline and QoS policies apply their offload wait threshold both when
placement waits and when a selected D reports exhausted workspace.
`DecodePolicy::offload_delay` exposes the threshold to the router's deadline
calculation. The router wakes at the first outstanding threshold even with
periodic polling disabled. Custom policies can override
`DecodePolicy::offload_after_wait` for workspace failures and return a delay
when they need a timed decision.
A private full-page suffix keeps the handoff on P. With a staging grant,
the node copies the tail and handoff state to host memory. The router
requires the matching successful transfer receipt and a pin for any sealed
prefix before releasing P's lease. A failed transfer leaves P as the source.

`START_DECODE` supplies a new lease and the copy plan. Until D reports the handoff pull complete, the
router retains the source as either a workspace lease or a staging grant. A successful `KV_LOADED`
releases that source and converts the decode reservation to active generation. Transfer failure
terminates the request. See [failure handling](fault-tolerance.md) for cancellation during a copy.

## Local continuation

A hybrid replica can keep the request on the same worker. The router acquires one lease without private
handoff slots. The node installs the generation output path at admission. After the first token,
`HYBRID_PREFILL_DONE` removes the prefill charge while decode continues. `FINISH_LEASE` ends the
allocation.

The [node integration tests](../../crates/keel-node/tests/node_e2e.rs) cover the execution paths. The
[router tests](../../crates/keel-router/tests/router.rs) exercise delayed acknowledgments, failed
transfers, and cache ownership.
