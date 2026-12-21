# Quality of service

Keel can share a prefill pool among service tiers while assigning each decode replica to one tier at a
time. The [keel-qos library](../components/qos.md) combines queue reservations, weighted prefill work, and decode
concurrency limits. A tier can have a large prefill share and low priority for borrowing decoders.
These controls govern different resources.

With no configured groups, the model uses its ordinary scheduling policy. With groups enabled,
`x-keel-tier` selects a tier and the gateway supplies a default when omitted. Deployments that restrict
tier access should authorize this header at ingress. Group IDs follow configuration order, starting at
one. Requests in a tier follow the same ranking rules. No tenant subqueues are created.
The physical namespace governs KV reuse. Billing identities and formulas only affect
[response accounting](prefix-caching.md#physical-isolation-and-logical-accounting).

[Gateway and preprocessing budgets](../components/gateway.md#tier-admission) apply
separately on each process before jobs reach the router.

## Preprocessing placement

The version 2 node heartbeat carries CPU, queue and compiler pressure in
the same workload generation as the request counters. Upgrade the router
before its nodes. The router accepts version 1 heartbeats with pressure
unreported. An older router cannot process version 2 heartbeats, so roll
nodes back before the router. This compatibility applies only to the
heartbeat, independently of other negotiated components.

The default router compares eligible workers in linear time. Health,
model, tier headroom and media stash checks apply before load balancing.
Fresh worker reports take precedence over reports older than two seconds.
With only stale reports the router continues using provisional work, and
each worker enforces admission locally.

Worker pressure takes the maximum of concurrent requests per worker thread
(scaled), the busy fraction plus queued tasks per thread, and queue wait
relative to service time (both clamped), then adds a bounded surcharge for
compiling, queued or recovering helpers and any provisional dispatch
estimate. Compiler saturation alone never rejects an ordinary request.
Small local requests and rendezvous affinity can keep their preferred worker
within the configured load bounds.

For each lookup the router estimates work in 64 KiB body units (1 to 16)
plus four for media. Each unit costs half an in-flight request until the
next accepted worker report or a 250 ms accounting window ends. Equal
scores favor the least recently selected worker. This estimate never
reserves a physical seat. Registration resets the estimate, and reports
from another generation cannot refresh it.

A gateway retry or a locally saturated worker can use
`router.locate_preprocess_away` to avoid the last process for one selection.
The hint preserves the only eligible worker and respects reported tier
headroom. Gateways can use `router.locate_preprocess` with older routers.

## Bound queued work

The router enforces three independent budgets on preprocessed jobs.

| Resource | Global limit | Group reservation | Group ceiling |
| --- | --- | --- | --- |
| Requests | `max_prefill_queue_requests` | `reserve_requests` | `max_requests` |
| Estimated bytes | `max_prefill_queue_bytes` | `reserve_bytes` | `max_bytes` |
| Soft-pinned pages | `max_pinned_queue_pages` | `reserve_pin_pages` | `max_pin_pages` |

A group keeps its unused reservation. For example, if a queue holds 16 jobs and reserves four for
`interactive`, all other groups combined can hold at most 12. Reservations must fit the global limit
and each group's ceiling. Protect both count and bytes when a few large prompts could exhaust the queue.

A group limit can reject a request with `tier_queue_full` or `tier_queue_memory_full`. Insufficient pin
capacity only skips the pin. A queued job's estimated size includes tokens, page keys, media
references, and request metadata. Compressed image bytes held by a preprocessing worker and temporary
workspaces require separate budgets.

`queue_timeout_secs` bounds each queue stage. Zero disables that timeout. A group's `max_queue_wait_ms`
bounds cumulative waiting across prefill, vision preparation, Link backpressure before acceptance of
`RUN_PREFILL`, decode queueing and transparent retries.
The earlier deadline applies. Time executing prefill or generation does not consume the cumulative wait
budget. A timeout reports `prefill_queue_timeout` or `decode_queue_timeout`.

## Control prefill admission

`max_active_prefills` and `max_admitted_kv_pages` cap work per replica. A request costs
its rounded-up prompt page count minus the reusable contiguous prefix
already in that producer's workspace. Pages gathered from another pool
still count. A state-only engine costs one slot. A full local hit still
uses a request slot. Group running limits and reservations use the same
units. The lease records the charge once and returns it on completion,
cancellation or failure. Physical growth reserves, queue pins and billing
are separate. Waiting for vision preparation does not reserve a lease.
At a positive page limit, a fully resident request can enter with zero
additional pages if a request slot is free. Lowering the limit below
current usage blocks new admissions until usage falls back within the
limit. A manual zero page limit pauses even fully resident requests.

The physical check uses the minimum free slots across required page kinds.
For every live Prefill lease, subtract the length of its allocated page
table from its rounded prompt pages, flooring at zero. The sum is growth
still owed. Free slots already exclude shared prefixes, unsealed allocations,
handoffs and transfers. The router subtracts growth once, then charges each
proposal the larger of the prompt and its initial allocation, less resident
pages. An incremental lease allocates its first chunk and margin and grows
on demand. Its future growth remains protected. A state-only workspace
uses its own slot checks.

After 500 ms of cumulative queue wait, a request blocked on logical pages
or physical headroom can reserve the feasible producer with the smallest
page deficit. The charge must fit after draining, within the tier ceiling
and other tiers' reservations. The planner checks the oldest eligible aged
waiter before tier selection. Younger work in any tier can use surplus
space or another worker. Cache warmth, media and suffix length do not
determine eligibility for a hold. The planner recalculates holds every
sweep without acquiring a lease. A physical shortage can trigger cache
reclamation even when no dispatch reaches the allocator.

Each group's optional `running` table protects active Prefill work per replica. It uses
`reserve_requests` and `reserve_pages` for the unused portion of the reservation and
`max_requests` and `max_pages` for ceilings. Defaults reserve nothing and impose no additional
ceiling. Size the sums within the smallest participating replica's sequence and full
prompt page capacities. With `lend_idle_max_pages`, other tiers can use an idle tier's reserve
for prompts up to that size. New borrowing stops when the owner has compatible work in the
queue. Admitted requests finish normally. These are logical Prefill charges. Decode,
handoff state, physical KV availability and manual limits can still restrict admission.

`max_gather_bytes_per_round` bounds newly planned remote prefix bytes per
policy invocation. The default permits any size. Zero permits local use
and joining existing loads without starting a new gather. For up to eight
pages the planner checks whether all missing components are already loading
into the chosen workspace. Admission validates the tickets again.

The planner prefers an alternative that preserves the full parent chain.
A gather that fits a fresh round can wait for the next invocation when
another proposal spent its credit. If no permitted placement can gather
the prefix even in an empty round, execution can fall back to local pages.
This can prevent [publication of the suffix](prefix-caching.md#from-lookup-to-execution).
The planning budget is separate from transport rate limits.

To keep prefill from outrunning generation, the policy calculates a shared admission window for each
model, tier and compatible [handoff pool](../architecture/scheduling.md).

```text
available = max(0,
    free_decode_slots
    + eligible_decoders * handoff_backlog_per_replica
    - queued_handoffs
    - unbound_prefills)
```

Each decoder contributes the smaller of its physical and policy headroom. Existing bindings already
count against decode capacity. A queued handoff or unbound Prefill counts
against the window only if a serving decoder with positive capacity can
accept its context and transfer path. Busy compatible decoders still
count. A request waiting for a larger decoder to return leaves smaller
decoders available for compatible jobs.
A hybrid continuation consumes only one physical sequence slot. For example, four free
slots on two decoders, a backlog allowance of one, two queued handoffs, and one unbound prefill leave
room for three new prefills. The default backlog allowance is one request per decoder. A value of zero
restricts new work to current openings. Increasing the allowance can keep decoders busy for short
outputs at the cost of more live handoff state.

The [service ledger](../../crates/keel-scheduling/src/service.rs) compares the work of
contending groups divided by `prefill.share` in each shared model and prefix pool.
Each submission costs the estimated nanoseconds of its actual row span.
Workers also report raw row counts for throughput. The router reconciles
[per-lease forecasts](../components/router.md#prefill-service-accounting)
as these counters arrive. Setting `prefill_share_barrier = false` under `[router.qos]`
disables this cross-tier Prefill share barrier globally for all groups: the router ranks
eligible waiting prompts across tiers in one shared pool, skips per-tier producer regions
and cross-tier fluid share contention, and instructs workers to assemble ragged Prefill steps
without per-group share partitioning. Decode tier isolation, `running` and `queue` quotas,
and per-tier Prefill usage accounting continue to apply. This global toggle can be switched
between enabled and disabled at runtime without draining active requests.

The grouped [admission queues](../../crates/keel-qos/src/scheduling/queue.rs)
rank requests within each tier by `min(work_ns, 2 × step_ns) − wait_ns`.
The reference is the producer with the shortest calibrated full step at
cursor zero in the pool, including launch setup. Variable work uses its
curve at the estimated restore cursor. Ties prefer earlier arrival and
input order. After two reference steps of waiting, a fresh arrival cannot
win on size alone. Custom queue ranking can override this order. Queue
deadlines, the downstream window, and physical admission still apply.

The [Decode scheduler](../architecture/disaggregated-serving.md) compares a bounded window of
queued handoffs using remaining wait budget, cumulative wait, compatibility and
destination cost. It matches claims to projected slots before attempting each real lease.

## Rolling cost windows

Prefill uses one [cost curve](../../crates/keel-scheduling/src/cost.rs)
for placement, per-request allocation and actual submitted work. Let
`p` be the physical cursor after restore or replay and `n` the number of
rows to compute. For a base rate `a` and increment `b` per 131,072 rows,
the estimated work in nanoseconds is

```text
C(p, n) = a n + b ((p+n)^2 - p^2) / 262144
```

The implementation rounds cumulative values at the two boundaries.
Splitting a span across steps preserves its cost. The inverse converts a
grant to the largest integer row count that fits. Billing, transfer time,
Vision and fixed launch overhead stay outside the service ledger.

### Tier regions

Within a model and cache domain, the router orders healthy dedicated
producers by replica ID. Each contributes a unit of service time. In tier
declaration order it cuts consecutive intervals proportional to
`prefill.share`. With four producers and weights 4, 4, 1 the intervals
span 16/9, 16/9 and 4/9 producers. The second producer straddles the
first two tiers and the fourth straddles the last two. Hybrid producers
retain the declared weights so local continuation remains eligible.

An interval is a soft placement preference. The [placement score](../components/qos.md#prefill-placement-costs)
can send work outside it when the home region fills or another location
is cheaper. Overlapping tiers use their fractions of the worker. A borrower
outside its interval carries its normalized pool share so it can still
progress when an owner returns. Targets are not hard utilization guarantees.
Physical constraints and outstanding work affect the observed split.

### Per-request allocation

At every scheduling opportunity the [allocator](../../crates/keel-scheduling/src/allocation.rs)
considers all ready cursors together in one ragged batch.
The virtual budget is the estimated work of a feasible step times the
[planning horizon](../reference/configuration.md#prefill-cost-policy).
The tier grant is `min(feasible demand, share × water level)`. The common
water level exhausts the budget or all demand. An idle tier reserves no
compute. Grouped and ungrouped execution use the same solver.

Within a tier the instantaneous weight is `remaining_cost ^ cost_exponent`.
There are no tenant subqueues. At the default exponent 0.5 the square
root of remaining cost decreases at the same rate for all requests.
For progress `z`, a request of cost `C` has residual work
`max(0, sqrt(C) - z)^2`. The solver sorts completion and cap boundaries,
then solves a quadratic for the active segment. Zero gives equal service,
one gives proportional service, and negative exponents favor cheap work.
Other exponents use a bounded numerical solve. A per-member execution cap
limits how much of the grant can be delivered. Spare work returns to peers.

### From a window to one step

The horizon is a planning interval. Only the next physical ticket is
submitted. The worker carries forward the difference between the ideal
fraction of actual step cost and the actual service received, at both tier
and request level. Debt is bounded to two step budgets. The planner orders earned grants
relative to deliverable window work. A skipped ready peer keeps earning
credit. Every cursor can contribute rows to the same physical step.
The planner first reserves legal minima. Selected members with positive
credit may finish their suffix in the same step if the remaining rows fit
their cap, the physical space and the tier's remaining budget. The extra
work advanced across all tiers is bounded by one quarter of the
estimated step cost. Once a suffix exceeds the remaining advance budget,
one additional member per step can finish if its full cost fits both its
earned request credit and a quarter step, and its tier can cover the extra
rows without borrowing from future steps. This preserves competing minima
while reducing repeated small launches. The planner then fills window grants and lends
spare capacity to any ready work within member, chunk and page limits. Accepted advances count toward both
request and tier service.

The [engine](../components/engine.md#prefill-submission-and-packing)
enforces page, tail, lookahead, member and Decode limits. It settles only
accepted rows. Discarding a proposal or rebuilding it does not spend credit.
New arrivals enter the next planning pass. In-flight tickets remain fixed.
A worker can use the entire physical batch for one prompt, including one
from a low-share tier. There is no fixed maximum delay in milliseconds.

## Set decode capacity

Within a group's `decode` table, the planner uses the sum of the serving
replicas' individual limits, including any calibrated profiles.

- `preempt_batch` defaults to 16 and sets the normal per-replica ceiling.
  Demand beyond the total normal capacity can trigger borrowing.
- `queue_batch` defaults to `preempt_batch`. When no more replicas can be
  borrowed, the planner may expand up to each replica's calibrated ceiling
  and physical capacity. Excess requests remain queued.
- `return_batch` optionally sets a hysteresis ceiling for returning a
  borrowed replica. The default uses `return_below_percent` of remaining normal capacity.

Lowering a limit leaves active sequences running. The planner can require the oldest wait to reach
`degrade_after_ms` before increasing concurrency (and acts as an escape hatch if a tier is waiting
on preemption sustain). A configured cumulative wait limit must exceed `degrade_after_ms`.

[Capacity profiles](../components/qos.md#calibration-and-replay) use execution topology, hardware, speculative width and mean active context length. For a
matching width pair the planner uses the smallest context bucket covering the workload, falling back to
the longest bucket. Without a matching pair it uses group limits. An adaptive speculative schedule can
cross several profiles as concurrency increases.

For a measured curve, each point pairs replica concurrency with backend tokens per second per stream.
Concurrency must increase and rates must stay positive and nonincreasing. Between `[4, 145]` and `[8,
115]`, a target of 130 gives six concurrent streams by linear interpolation. The planner rounds down
and does not extrapolate beyond measured concurrency. The rate target remains sensitive to context mix
and live worker performance. Use gateway delivery measurements to evaluate client experience
separately.

When the normal pool fills, the planner assigns extra slots in proportion to each replica's remaining
headroom up to its peak. It resolves fractional remainders by size and uses replica ID to break ties.
For example, if three full decoders can each grow and only one request is waiting, the group opens one
additional slot in total.

## Share Decode slots

A dedicated managed Decode replica can accept work from one additional
tier while it keeps serving its owner. Sharing is off by default. In the
owner's `[[router.qos.groups]]` entry, set `decode.share_slots` and turn off
whole-replica lending. The guest must have its own compatible Decode route.

```toml
[[router.qos.groups]]
tier = "standard"
priority = 10
decode.preempt_batch = 96
borrowing.allow_borrow = false

[[router.qos.groups]]
tier = "welfare"
priority = 0
decode.preempt_batch = 128
decode.share_slots = { tier = "standard", reserve = 32, max_slots = 96 }
borrowing.allow_lend = false
```

Both limits are positive and their sum must fit the owner's `preempt_batch`.
Each owner replica in the example can serve up to 96 standard sequences.
At least 32 normal seats remain available to welfare, including any it
already occupies. Welfare can use all 128 when there are no guests. If
welfare occupies 50 seats, at most 78 remain for standard. A smaller live
limit reduces the shareable capacity first. Expansion to `queue_batch`
does not create extra guest seats.

The router considers available seats alongside the guest's usual candidates
on each early bind and queued handoff. Normal placement costs apply even
before the guest's own replicas fill up. The owner keeps its tier and role.
The guest's `borrowing.allow_borrow` controls whole-replica moves independently.
Manual admission limits, a non-base placement, or queued Decode work for
the owner stop new guest admissions. The owner can still admit its own
work. Sharing reserves concurrency only. A long context can still exhaust
KV pages, and a shared batch can affect per-stream throughput.

The Prefill plan counts guest seats against the same physical budget as
owner seats. Guest seats add no speculative backlog allowance. Live leases
charge reservations, transfers and generation once, retaining the original
request tier through completion. Replacing or removing a share via
[the runtime API](../operations/runtime-configuration.md#read-validate-and-apply)
applies to new leases. In-flight requests continue and count against the
remaining allowance, even when their original tier no longer has access.
Inspect [replica activity by tier](../reference/admin-api.md#replica-operations)
to measure actual use.

## Preempt and return replicas

The [resource planner](../../crates/keel-qos/src/qos/planner.rs) can enforce static limits
without automatic role changes. With `rebalance.enabled`, it evaluates tiers in **strict
descending `priority` order** within each compatible domain (multiple groups must declare
strictly distinct `priority` values). `rebalance.pd_balance` also permits moves between dedicated
prefill and decode roles. Hybrid workers contribute capacity but stay out of automatic role changes.

Each Decode replica starts on a `home_tier` (`Normal` when `serving_tier == home_tier`,
`Preempted` when `serving_tier != home_tier`):

- **Ordered preemption (`borrowing.preempt_order`)**: Scan candidates in declared preference order.
  Entries accept tier selectors (`"interactive"`), explicit 0-based tier slots (`"interactive:1"`),
  explicit node slots or endpoints (`"node-w1:1"`, `"node-w1:d1"`), and `"replica:<id>"`.
  In ordinary borrowing, all selector types respect the donor's `min_replicas` floor,
  lending policy, overflow node filter and replica lock/manual protections; an explicit
  list can still protect reserved replicas by omitting them. Emergency recall of a sole
  home replica remains the exception described below.
- **Hard and cascading preemption**: A healthy, unlocked, non-manual Decode replica is preemptible
  by tier `T` whenever `priority(serving_tier) < priority(T)`, whether the donor is `Normal` or
  already `Preempted` by an intermediate tier, and even while the lower-priority donor tier is
  saturated. Lower-priority tiers never preempt higher-priority tiers (only a tier with zero
  remaining replicas, such as `min_replicas = 0`, may emergency-recall its sole home replica).
- **Smooth in-place Decode↔Decode takeover**: Same-engine `Decode -> Decode` tier switches
  (`restart = false`) do **not** drain active sequences to zero. The old tier immediately stops
  admitting to the switched replica while its in-flight sequences finish uninterrupted and continue
  accounting to their originating tier. The replica immediately joins the new tier, and router
  admission compares total active sequences (including still-finishing old-tier sequences) against
  the new tier's effective batch limit (`preempt_batch`, or expanded `queue_batch`). The instant
  total active sequences drop below that limit, the new tier smoothly begins admitting without an
  idle tail gap.
- **Return hysteresis** uses the capacity left after removing one replica.
  Demand must fit the sum of the remaining normal limits capped individually
  by `return_batch`, or `return_below_percent` of remaining normal capacity
  when that cap is unset. With proactive borrowing enabled, demand must also
  stay below the remaining pool's `borrow_at_percent` trigger.
  The planner selects in reverse `preempt_order`, preferring lighter load
  within a policy rank. It keeps an eligible candidate at that rank as load
  shifts between peers. The same return must qualify continuously for the
  longer of `return_hold_ms` and the tier sustain interval. The decoder
  goes home or, with ordinary placement, directly to an eligible intermediate
  tier that needs it. See [move timing](../components/qos.md#move-timing-and-capacity)
  for admission during the hold.
- Apply one role transition per domain at a time and recheck capacity afterward. The router normally
  samples the planner every 200 ms. The default pressure duration is 2 seconds and the default cooldown
  is 30 seconds. Cooldown starts on acknowledgment.

`queue_on_failover` allows bounded queueing for an eligible fallback route. It requires automatic
rebalancing, borrowing permission, a nonzero borrowing allowance, and a positive global queue timeout.
A pending move provides no execution capacity until the node confirms it.

## Compare policies offline

Use [offline simulation and Router replay](../components/simulation.md)
to compare tier policies on repeatable workloads. The virtual clock uses
supplied physical hits and configurable worker costs. Router replay drives
physical leases, cancellation and failure handling with synthetic events.

## Engine-owned scheduling

A whole-request endpoint contributes local generation capacity to its
authorized tier. The request limit is bounded by the endpoint's reported active and queued
capacity (`max_active_requests`, `max_active + max_queued`, and for
`NativeConnector` also transfer-grant and unretired-ticket limits), the
tier's `running.max_requests` limit, and a positive `decode.preempt_batch`
limit. The router reserves a permit before sending Start. Native
priority is advisory. A step latency sample is unavailable for this driver.
Only an authorized Produce to Consume edge contributes remote decode
capacity. Mixed mode is independent of both choices.
