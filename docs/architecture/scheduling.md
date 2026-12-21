# Scheduling

The router chooses where a request runs. Each replica decides which ready sequences to execute in its
next step. Separating these decisions keeps per-step scheduling local while allowing the router to
account for competing requests across the cluster.

## What each decision reserves

| Decision | Owner | Effect |
| --- | --- | --- |
| Locate a preprocessing worker | Gateway and router | Route input processing to a host with suitable capacity. |
| Accept a job | Router | Charge queue space and optionally pin a prefix for a limited time. |
| Place vision inputs | Router and node | Keep image preparation on one replica while the request remains queued. |
| Admit prefill | Router | Charge the replica, acquire a cache lease, and authorize any page loads. |
| Bind a decoder | Router | Reserve a compatible destination for a [handoff](disaggregated-serving.md). A local hybrid continuation uses its original lease. |
| Submit a batch | Replica | Choose ready members, execution mode, and token counts within engine limits. |

A successful queue submission does not imply a device reservation. A policy proposal can also become
infeasible by the time the router processes it. The router checks each proposal against current
allocations before dispatch.

## Selecting an eligible route

A preprocessed job carries a model ID, a service tier and, when available, one
cache domain and its full-page keys. That domain is a placement hint. Two
replicas of the same model can serve independent cold requests even if they
cannot exchange a single byte of state.

The [domain selector](../../crates/keel-router/src/router/admission/domains.rs)
compares healthy producers with enough workspace and context. It checks
decoder reachability, sequence capacity, media placement and incremental
page limits. It prices queued and replay spans with the configured path policy, accounting for
each domain's page size, reachable prefix, local residency and restore
alignment. A producer in a different domain can win even when the original
domain has a hit. Within the selected domain, the built-in policies check
`PreprocessedJob::meets_generation_limits` for producers and downstream
decoders before ranking. This includes the registered prompt ceiling and
generation capabilities. Lead binding and live admission recheck the
contract before acquiring a lease.

When native and managed execution can both serve a request, the router
compares complete candidates through `PrefillPolicy::path_cost`. A native
candidate is a private generator or a producer and an authorized connector
consumer. The managed projection includes accessible state, producer backlog,
gather pages and a reachable decoder. A fully occupied or unavailable managed
route cannot take precedence over an available native permit. The QoS policy
estimates service time with the selected topology profiles, the configured
output horizon and the transfer estimator. Ties favor immediate native
dispatch. A price is advisory. Only actual admission acquires resources.

The router indexes unpublished native requests by their dispatch deadlines.
Publication ends queue charging for that stage. A connector consumer has
its own dispatch interval and inherits the producer's accumulated queue
wait. Neither model execution nor connector operations spend the queue
budget. Each outstanding connector command has a separate progress timer.
If the consumer times out before publication, release its activated grant
and wait for the receipt before recycling its request ID.

A producer must confirm its continuation and retire its stream before
the router reserves a read grant. A cancelled or failed producer can
release the unused destination seat immediately. A published producer
keeps its permit and request ID until its stream retires or its owner
is fenced. Cut receipts must match the entire 64-bit permit.

The router derives each key chain from the same prompt, media spans and
normalized physical tenant. Checkpoint authorization uses the original
tenant. Logical billing retains its independent request identity across
attempts. The [queue](../../crates/keel-router/src/queue.rs) charges alternate
key chains against global and tier byte budgets. Under pressure it can
estimate an alternate domain as cold and build the chain only when selected.
A replacement can use the bytes of its previous chain. A view that would
exceed the remaining budget cannot replace it.

Each scheduling tick revisits up to 64 queued requests that need domain
selection. The sweep fixes its tail so that continuous arrivals cannot keep
older entries from another visit. The router requests another poll while a
slice remains, even when the current slice produced no candidate. If input
or a workspace retry changes availability during a sweep, the router finishes
the fixed tail and revisits earlier entries in a fresh sweep.
A homogeneous queue aligned with the only
live domain skips this pass. Re-selection preserves queue order, elapsed
wait, deadline and retry state, and releases the old soft pin. Pending or
prepared vision inputs fix the producer until they are released. An
authorized prefill retry may rebuild its keys for a different domain after
the prior attempt has been fenced.

Prefill replicas can serve multiple tiers. A decode replica serves one tier at a time. A hybrid replica
participates in both pools with one set of sequence slots and one workspace. Local continuation
requires a matching tier, policy approval, and decode capacity. Otherwise the router looks for a
different compatible decoder.

Prefix reuse and handoff have separate compatibility checks. A matching prefix domain alone cannot
establish that two replicas can exchange private generation state. Direct transfers require compatible
physical layouts. Redistribution needs a model-declared directed conversion
and a compatible [engine contract](engine-contract.md). A cold re-execution
in another domain never uses the original domain's physical pages.

### Bounded handoff and timeout processing

Each Decode sweep starts with one cursor per nonempty tier. The router
visits tiers in round-robin order and follows enqueue order within each
tier. Each cursor stops at the enqueue stamp captured when the sweep
started. A retry with the same request ID must wait for a new sweep.
Cancelled positions count toward the poll budget. If cancellations
compact a queue, the cursor resumes after the last visited stamp.
The router rechecks eligibility and available slots for each policy window.

During a budgeted poll, the router processes expired managed Prefill
and Decode requests in deadline order within each stage. The respective
admission and candidate budgets also bound each expiry pass. Native
dispatch timeouts get a separate pass of up to the Prefill admission
budget. Connector deadlines still fence expired transfers immediately.
A shared loop yield may shorten any request expiry pass. Outstanding expirations request
another poll and keep their deadline armed. Waiting for cleanup cannot
authorize a new placement or dispatch. Pending vision and offload commands
also recheck their deadlines at delivery. While draining a Prefill expiry
burst, the router defers full-queue planning until it clears the deadlines
that were due when the burst started. Later expirations cannot postpone
the next planning pass. An explicit full `Router::step`
processes all due entries.

## Model scope and planner policies

`QosPolicy::into_router` accepts one model ID, `ModelScope::Selected` for an explicit set, or
`ModelScope::All` for every registered model. Placement and resource planning use the same
scope. With separately installed policies, model discovery and admission require both
`PrefillPolicy::accepts_model` and `ResourcePolicy::manages_model`. Out-of-scope jobs receive
`unknown_model` before queue insertion even when the router permits queueing without a route.

All selected models share the configured tiers and the router's queue budgets. The planner
tracks demand, headroom, standby donors and move clocks independently per model and handoff
layout. Two models with the same cache tag and geometry cannot lend replicas to one another.
For single-pool virtual replay, give each pool its own `QosPlanner`. The `project` method
returns no actions for snapshots that mix model IDs.

Use [planning hooks](../../crates/keel-qos/src/qos/policy.rs) on either `QosPolicy` or
`QosPlanner` for application-specific controls.

- `with_capacity_model` selects an estimator of normal and peak Decode concurrency. The
  [built-in estimator](../../crates/keel-qos/src/qos/capacity.rs) reads speculative width
  schedules and throughput curves. A custom estimator opts into width parsing by implementing
  `uses_spec_schedule`. Its inputs include the worker, target group and resolved compute
  profile. Use the model ID to calibrate different workloads on the same hardware.
  Manual limits take precedence. All estimates respect hardware sequence capacity,
  including the slots already used by remote Prefill on a hybrid replica. A peak below
  normal is raised to normal.
- `with_rebalance_policy` can veto a candidate by returning `None`, or return a priority
  to rank otherwise comparable donors. The same veto applies to standby and recall hints.
  The planner retains ownership of command construction, generation fences, drain and
  cooldown. Set `rebalance.enabled` to false to keep capacity limits without automatic moves.

The [two-model tests](../../crates/keel-qos/tests/pools.rs) show scoped discovery,
capacity customization and independent loan acknowledgements.

## Projecting downstream capacity

For each planning round, the router groups replicas that can exchange private handoff state.
It checks model, vocabulary, page size, prefix and handoff tags, and rank and slot layouts.
A pool identifier is meaningful only inside that round. A draining producer still contributes
its outstanding handoffs to the pool. Only serving decoders with a positive capacity contribute
openings and a backlog allowance.

The grouped policy applies a separate [prefill window](../concepts/quality-of-service.md#control-prefill-admission)
to each handoff pool and tier. It first projects the largest pending prompts onto compatible
decoders, preferring open slots and the smallest adequate workspace. For example, when one decoder
fits 16 pages and another fits only eight, the second decoder cannot increase the number of
16-page prompts admitted. Previously bound requests already occupy a real slot.

Each producer exposes [physical headroom after outstanding growth](../concepts/quality-of-service.md#control-prefill-admission).
The planner excludes a producer with insufficient space before ranking,
so another producer can accept the prompt during the same sweep.
Remote production also needs a private slot for each handoff kind.
A Hybrid with no such slot can still continue locally on its own lease.
The baseline policy prefers producers and decoders with enough immediate
workspace before comparing load. It can try reclamation when none fit.
The router checks live lease tables again at allocation.

Within the round, each proposal updates the selected decoder's projected slot count, KV headroom
and marginal decode step cost. A remote proposal can spend a configured backlog position when all
suitable destinations are full. A local hybrid continuation requires an opening and shares its
prefill sequence slot. These forecasts expire at the end of the round. The router chooses and
checks the actual destination at binding time.

The [default seat matcher](../../crates/keel-scheduling/src/matching.rs) visits claims
in priority order. It takes the first free eligible seat when possible and searches for
an alternating path only when all direct choices are occupied. The search stops when
every seat has an owner. A later claim cannot evict an earlier one to make room.

## From queue to lease

1. The router rejects duplicate active or queued request IDs. The model policy validates and annotates
   the job before it enters the queue.
2. The router checks the full prompt against the workspace of compatible prefill replicas. For each
   replica the smallest slot quota among its `EveryPage` kinds limits prompt capacity. A prompt needs
   `ceil(prompt_tokens / page_tokens)` pages even when much of it is cached.
3. The queue enforces request and estimated byte budgets. The router confirms the chosen prefix after
   acceptance. A soft pin may keep cached pages available during the wait. Admission must still recheck
   availability.
4. The policy proposes a replica, a maximum prefix length, any required boundary state, extra pages,
   and scheduling hints. The router checks health, role, request compatibility, and both physical and
   policy limits.
5. A successful admission supplies page tables, private slots, and any owned or shared load tickets to
   the node. The worker waits for its input dependencies before executing text. If slots are
   temporarily unavailable, the router can initiate reclamation and try another job.

With `router.reject_when_no_healthy_replicas` enabled (the managed master
default), a missing compatible route can reject submission immediately (unless
`queue_during_decode_recovery` permits waiting for a recovering decoder). An
eligible standby may allow bounded queueing under
[tiered scheduling](../concepts/quality-of-service.md). Only a serving replica can execute the job.

### Waiting for a shared prefix

When another lease is writing the first missing page of a diverging prompt,
admission can wait for the common parent. The router finds the fork in the
two chains of page keys and counts shared full tokens beyond the queued
prefix hit. The wait scales linearly to one second at 65,536 shared tokens,
with a 200 ms floor and a one-second ceiling. Half the remaining queue
budget at enqueue always caps this interval. It starts at enqueue and
publication never resets it. Identical full-page chains and local-only
retries bypass this wait.

Page publication reopens the affected followers for admission. A producer
that completes, fails or is cancelled stops claiming the next page even
when handoff or outstanding copies still hold its lease. Followers recheck
the directory and all admission limits before dispatch.

## Images and prefix reuse

An image request requires a vision-capable prefill path. The router can skip encoding if the model
approves a contiguous local prefix covering all image spans. It excludes the last prompt token from
coverage because the engine must produce logits. The model can require additional replay.

The router verifies coverage again after acquiring the lease. If the match shrinks or depends on a
transfer, it releases the speculative allocation and schedules image preparation. Compressed media
remains associated with the original job for cleanup.

During preparation the router tracks the selected replica and its role generation. The request does not
hold a sequence slot or a GPU cache lease. With gather overlap enabled and a prefix hit, the node may
report readiness once all required images have been submitted. This permits cache loads to overlap
encoding. Text execution still requires both the embeddings and the cache data.

## Local scheduling

The router supplies the calibrated row cost and tier share. The worker
uses [one rolling window](../concepts/quality-of-service.md#rolling-cost-windows)
for all ready cursor lengths in grouped and ungrouped traffic. The deadline for an accepted queue
entry ends at dispatch. A rolling window does not start a new queue timer.

The allocator ranks both tiers and requests by their earned fraction of
deliverable work. Positive credit from earlier steps sets a floor in units
of the current step cost. A small suffix can add at most one point above
that floor. This keeps a continuously replenished queue of short prompts
from monopolizing a limited number of batch seats.

The [physical planner](../components/engine.md#prefill-submission-and-packing)
reserves Decode rows, applies the member, page, lookahead and tail limits
and validates the proposed spans. Only actual submitted spans are charged.
On a backend without chunked Prefill, a Decode reservation can exclude a
whole prompt that fits a dedicated launch. After a smaller prompt gets
service, the next eligible Prefill turn rotates among those excluded
prompts in slot order. An intervening Decode turn preserves this right.
An adaptive speculative schedule with no eligible batch for a staged
width returns a zero coalescing limit. The engine can still drain a single
staged proposal through its execution fallback.
Replica-owned `SlotOp` operations such as handoff saves and slot releases
can share the next step. For a Decode burst, an idle replica can open a
[bounded coalescing window](../concepts/speculative-decoding.md#coalescing)
for local loads or imminent commits.

The worker chooses the final batch and reports progress to the
router.

See the [router](../components/router.md), [node](../components/node.md), and
[engine](../components/engine.md) for implementation details.
