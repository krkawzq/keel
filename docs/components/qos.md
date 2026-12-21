# QoS policy composition

[keel-qos](../../crates/keel-qos/src/lib.rs) combines reusable scheduling algorithms
with an adapter for the [router](router.md). Applications can override one decision
while retaining the built-in lease, quota, and request lifecycle checks.

## Choose a role planner

For one model and one decode tier without service groups, a managed master
can enable `[router.role_balance]`. The [RoleBalancer](../../crates/keel-qos/src/balance.rs)
uses the configured tier or the gateway default and can change the prefill
and decode split. It is disabled by default. Setting `restart_on_switch = true`
emits `restart: true` transitions so supervised replicas restart into the target
role template (`[roles.prefill]` / `[roles.decode]`) while preserving Master-owned
KV storage, allowing donors whose current process lacks the target execution mode
or `VISION_BATCH_V1` to switch roles. This planner abstains when it sees a
decode replica on a different tier. The balancer prices the queued work on
the first serving worker of each role and uses each worker's calibrated
Prefill and Decode rates to estimate the change in drain time. A move
must leave a complete set of producer-to-decoder routes. Use service
groups when only some directed pairs are supported.

Declaring any `[[router.qos.groups]]` selects `QosPlanner`, including for a
single group. Configure replica movement under `[router.qos.rebalance]`.
The master rejects enabled `role_balance` alongside groups at startup and
during runtime validation.

### Move timing and capacity

Each compatible model and KV pool has separate clocks for in-place Decode
tier changes and Prefill/Decode transitions. `sustain_ms` and `cooldown_ms`
govern role changes. `tier_sustain_ms` and `tier_cooldown_ms` override those
values for tier changes. Omitted values inherit the corresponding role
timings. Ordinary tier returns also respect the borrowing group's `return_hold_ms`.
An acknowledged move starts its own cooldown. A missing route may bypass
the cooldown. A candidate blocked by cooldown leaves the tier eligible for
expansion up to `queue_batch` under the usual demand and delay checks.

The planner issues at most one new move per pool per pass. The ordinary
planner allows independent tier changes during a P/D drain or restart.
Elastic placement serializes automatic moves while a P/D change is pending.
A pending Decode tier
change blocks further automatic moves in that pool until acknowledgment.
An incoming loan consumes a borrowing permit immediately. Its target gains
capacity only after the node acknowledges the generation. Existing streams
continue to count against the physical slots on a decoder that changed tier.

All admitted decoders in a tier compete on the same
[placement costs](#decode-placement-costs), including loans from other
tiers and producers assigned by `idle_lend`. An in-place Decode tier
return can finish its [hold](../concepts/quality-of-service.md#set-decode-capacity)
while serving new requests. The role change stops admissions from the
previous tier and lets its streams finish.

For an ordinary return to Prefill with a positive `return_hold_ms`, the
planner pauses new Decode admissions on the selected replica once the
remaining capacity meets the return threshold. The hold starts when both
physical occupancy and charged Decode leases reach zero. If the return
loses eligibility, the next plan restores the serving grant. Elastic
recalls use the transfer procedure below.

### Elastic loans

With [elastic placement](../reference/configuration.md#elastic-prefill-and-decode-loans)
active, the grouped controller owns every automatic P/D decision. Observe
mode reports candidates and vetoes while admission limits and independent
D tier changes continue. Enforce mode closes admission and attempts
[live request transfer](#live-request-transfer) before the existing role
generation barrier. The role command always uses `restart = false`.
Incompatible incumbents drain in place and can delay the move.

The router evaluates each compatible model and cache pool independently.
It preserves base roles and tiers, reserves an idle slot on issue, publishes
it on ACK, and releases it on return or abort. Pending moves provide no
incoming capacity. A decoder already on loan can only return home. A
producer serving Decode cannot donate to a different tier. Policy replacement
keeps acknowledged loans, in-flight commands and their clocks and restarts
pressure sampling. A temporarily unavailable replica retains its slot and
borrowing permit until it returns, is adopted or leaves the pool. A rejected
export releases only its reservation. A rejected recall retains the loan.
An explicit placement change on a borrowed replica must take it home first
unless the operator adopts the current placement.

Use `Router::tune_policy_with_resources` to update routing and placement
together, or `Router::try_set_resource_policy` for a checked planner update.
The runtime validates the proposed group and slot identities before applying
the update. Disabling elastic placement with outstanding loans keeps the
ledger visible and lets pending commands settle. Automatic P/D decisions
in that pool stay paused until operators return or adopt the loans, or
re-enable enforcement. Other pools use the ordinary planner when off.

1. Restore a missing Prefill floor or needed Vision route first. Recall a
   compatible producer before considering a safe decoder. Recovery bypasses
   residence and cooldown. If no safe recall can restore a missing producer
   or Vision route, an eligible decoder may be lent even with an outstanding
   producer loan. The donor must still meet all lending and capacity checks.
   A donor tier with a Decode deficit can reclaim its
   own decoder early if the producer and Vision floors survive.
2. Require [eligible queued work plus excess in-flight work](../design/elastic-prefill-decode.md#p-pressure-idle-slots-and-returns)
   at or above the high watermark for `sustain_ms`. The Router exposes
   remote producer leases and bindings through `InflightView::remote_prefills`.
   The planner joins running requests to `ReplicaState::prefill_work` by lease.
   The `qos.elastic` event reports queued `prefill_us`, total `inflight_us`
   and eligible `excess_us` separately.
3. Recall a safe producer with the least drain work. If none are on
   loan, search `protect_order` backwards. A donor tier must continuously
   satisfy `A < N * pd_lend_below_batch` for `sustain_ms`. Count dedicated
   serving decoders with positive normal capacity, including locked peers.
   Sum the larger of effective and charged seats on each, including draining
   users from another tier. Equality protects the tier. A candidate must
   serve its base tier, permit lending, leave the configured minimum and
   retain normal capacity for incumbent and arriving work. Both recalls
   and donations exclude emergency seats and apply any lower `return_batch`
   per remaining replica. A manual limit can reduce protected capacity.
   A Decode queue vetoes removal. Even a zero tier floor cannot authorize lending
   the pool's last serving dedicated decoder to Prefill.
4. Require low total remaining work and no eligible queued or excess work for
   `idle_hold_ms`. Return a borrowed decoder to its base tier first. Otherwise
   fill the first eligible free slot, including earlier holes. The sequence
   never wraps. Keep the Prefill floor and last Vision producer. Ordinary
   returns and recalls respect residence. New loans respect return cooldown.

Within a recall set or the first eligible donor tier, prefer a replica with
no physical or charged seats and no outstanding role dependencies. For busy
peers take the largest of physical occupancy, charged Decode seats and role
holders. Prefer fewer holds that cannot request early producer release,
then fewer such reservations, fewer total reservations and the shortest
remaining bound prompt tail. Missing producer progress ranks last. A
release candidate still owns its seat until confirmed. Break ties by
highest occupied slot for recalls, then smallest replica ID. These signals
rank candidates without charging any request twice or relaxing a floor.

The Router exposes active, retiring and moving dependencies through
`InflightView::role_holds`. Queued handoffs still using producer memory
also count. The `qos.elastic` event reports the candidate's `role_holders`,
`reserved_seqs`, `release_candidates` and `longest_bound_rows` (4294967295 for unknown progress).
`qos.rebalance_candidate.active` already includes reservations. The ranking
does not predict how many tokens an active stream will still generate.


For a newly assigned single-node managed producer with idle lending configured, the
template assigner keeps an explicit speculative schedule or inherits the
Decode template schedule when the producer has zero fixed width and no
adaptive entries. `no_draft` disables inheritance. The producer keeps its
own batch, chunk, memory and graph settings. Binding checks the negotiated
width and execution modes. An unsupported configured width can fail binding.
The default policy uses prompt rows for Prefill and selects the negotiated
speculative schedule on Decode. A zero chunk on a decoder allows Prefill
up to its own batch token budget, subject to prompt and step constraints.
For example, a decoder with 2048 tokens cannot run a 16384-token step.

For [symmetric profiles](../design/elastic-prefill-decode.md#symmetric-profile-activation),
the planner uses the negotiated envelope to evaluate donors, including
a decoder that can activate Vision. Current placement uses only the
acknowledged resident modes, limits and Vision feature. A decoder with
inactive Vision cannot receive an image Prefill until the role ACK.
A symmetric Step envelope has a stable pair of roles for pool identity.
The active Produce or Consume projection therefore uses the same loan
ledger, slot reservation and cooldown clock. The current projection still
controls execution. Manual tier changes and P/D moves in that pool serialize
with each other.

`InflightView::queued_resumes` exposes parked work awaiting a seat. QoS
counts a queued generation as Decode demand in its original tier, and a
queued prompt as remaining Prefill work with one unbound Decode arrival.
When no open peer has enough workspace, parked imports request reclamation
for their full page footprint and keep their original pause deadline.
Once an import reserves a destination, its lease accounts for the seat.
During a parked prompt import, `RemotePrefill::importing_remaining` supplies
the checkpoint suffix for idle detection and the request retains its unbound
Decode charge. Direct transfers keep the active source until commit.
A prompt with an explicit zero page limit contributes no producer capacity.

Set graph capture on the producer at launch when the adapter requires it.
Check the registered schedule, supported roles and available graph shapes
before enforcement. Enabling loans on an existing session cannot add
missing speculative modes, a missing schedule or new graph captures.
A hot role change resets the policy's speculative observations. On a
masked-padding session with a nonempty capture receipt, the default split
policy checks the physical bucket, width and row count for a fused step or
both Draft and Verify before starting a proposal. A missing variant falls
back to ordinary Decode or defers a dependent step. A staged proposal
keeps its width and can drain in a smaller batch under the engine's
execution contract. A session without speculation uses ordinary Decode.
See the
[admin views](../reference/admin-api.md#fleet-inventory) for placement and vetoes.

### Select donors

`borrowing.preempt_order` ranks eligible donors. With a nonempty list,
only matching decoders may be borrowed. All selectors respect the serving
tier's `min_replicas`, lending policy, overflow node filter and replica
protections. An empty list falls back to `borrow_from`, then the default
priority policy. Set `allow_borrow = false` to disable new borrowing.

| Selector | Meaning |
| --- | --- |
| `interactive` | Decoders with this base tier |
| `interactive:1` | Slot 1 of this model's interactive tier |
| `node-w1:1` | Physical slot 1 in this node's replica registration |
| `node-w1:d1` | The named node and endpoint |
| `replica:7` | Numeric replica ID in this router |

Read `resource.node_slot` (`usize`, registration slot within the node) and
`resource.tier_slot` (`Option<usize>`, slot within the model and base tier)
under `nodes[].replicas[].resource` in the
[cluster snapshot](../reference/admin-api.md#replica-operations). Slots start
at zero. The router assigns tier slots in registration or adoption order
per model and base tier. A temporary move retains its slots. Removing a
replica leaves a hole. Adopting a different base tier allocates a new tier
slot. Recheck numeric identities after a router restart or node registration.
Use node and endpoint names for durable preferences.

## Configure service groups

The following file works with `--qos-config`. In a managed file put the top-level
fields under `[router.qos]` and prefix each table with `router.qos.`.

```toml
max_active_prefills = 8
max_admitted_kv_pages = 4096

[selection]
prefill_batch = 16
decode_window = 8
offload_wait_ms = 200

[rebalance]
enabled = true
pd_balance = false
sustain_ms = 500
cooldown_ms = 3000

[[groups]]
tier = "interactive"
priority = 20
max_queue_wait_ms = 1000
queue.reserve_requests = 8
running.reserve_requests = 2
prefill.share = 3
decode.preempt_batch = 64
decode.queue_batch = 128
decode.degrade_after_ms = 300
borrowing.preempt_order = ["batch:1"]
borrowing.return_below_percent = 75
borrowing.return_hold_ms = 5000

[[groups]]
tier = "batch"
priority = 10
prefill.share = 1
decode.preempt_batch = 128
decode.queue_batch = 512
borrowing.min_replicas = 1
```

Each group has a unique tier name, a strictly distinct `priority` when multiple
groups are configured, optional cumulative wait limit, and independent tables.
Unspecified fields use their defaults.

| Group table | Purpose |
| --- | --- |
| `queue` | Waiting requests, estimated bytes and pinned pages |
| `running` | Active prompt slots and pages, including optional idle lending |
| `prefill` | Relative share of the available Prefill compute budget |
| `decode` | Per-replica `preempt_batch`, `queue_batch`, optional `return_batch`, handoff backlog, overload grace, measured `profiles` and optional [slot sharing](../concepts/quality-of-service.md#share-decode-slots) |
| `borrowing` | Replica minima, ordered `preempt_order` selectors (or `borrow_from`), hysteresis return settings, and failover queueing |

The global `selection` table controls the batch limits for a single planning
pass. Prefill defaults to 16 proposals, Decode to a window of 16 (range 1–32).
The router can shorten both to respect the poll budget. `prefill_extra_pages`
and `decode_extra_pages` default to one and four respectively. Offload becomes
eligible after 200 ms. Priority breaks ties between tiers with the same
normalized service. Set `prefill_share_barrier = false` at the top level of
`[router.qos]` to disable inter-tier Prefill share ratios, producer regions, and
worker group-share partitioning globally for all tiers. See
[sharing rules](../concepts/quality-of-service.md).

## Transfer scheduling state

For a [planned handoff](../protocols/master-migration.md), build the target
policies from the same effective configuration before importing their state.
Call `migration_export(reference)` on each installed policy at the source and
`migration_import(bytes, reference)` on its counterpart in the target shadow.
Use the source monotonic reference at S and its equivalent on the target,
including the elapsed handoff time. Offsets are signed nanoseconds. Import
does not sample load, issue commands or run timers. Publish the shadow only
after all policies, jobs, leases and replica ownership have been validated.

| Policy | Scheduling payload | Preserved decisions |
| --- | --- | --- |
| `RouterPolicy` on `QosPolicy` | `qos-routing/1` | Ordered service pools and rotation cursor, per-tier activity, virtual service, unpaid lease forecasts, per-worker step and cost, and proposal counters. Rebuild pool bounds, totals and lease indices from the ordered records. |
| `ResourcePolicy` on `QosPlanner` | `qos-planner/1` | Single-pool and registered pool clocks, held proposals, cooldowns, wakeups, Decode targets and move reasons. Stable elastic loans retain slots, ownership, residence, return and demand timers. Drain issued moves and outstanding acknowledgments before export. |
| `ReplicaRolePolicy` on `RoleBalancer` | `qos-balancer/1` | Held pressure and its start time, plus the last decision time. |

Each QoS payload is a postcard tuple of schema name, exact configuration
bytes and state. Configuration and registered pool keys use named JSON
fields to retain optional members and tagged engine receipts. The deployment
binds the semantics of its stateless media cost function in its migration
profile. Function addresses never cross hosts. Unsupported capacity,
rebalance, selection or cost hooks block migration. A schema or configuration
mismatch, noncanonical payload or inconsistent ownership fails import before
changing the policy.

The default router checks a `composite/1` binding of all five stateless
components. Each component must opt in with its own versioned binding.
For a stateful combined policy, implement both `export_router_state` and
`import_router_state` on `PreprocessPolicy`. The blanket `RouterPolicy`
implementation dispatches to this pair. Custom resource and role policies
must supply their own migration methods.

## Embed in a router

Use `QosPolicy::default().with_qos(config)?.into_router(scope, router_config)`
to validate settings and share the cost and capacity policies with the planner.
Pass a model name, `ModelScope::Selected` with a set of names, or `ModelScope::All`.
A scope shares the tier definitions and queue ceilings. Models retain their own
service ledgers, handoff resources, move decisions and cooldowns.

Grouped Prefill planning visits active pools in round-robin order and
rotates the starting pool between passes. Each pool drops out of the
rotation when its candidates run out. For a pass with Q candidates and
P active pools, the rotation makes at most Q + P pool probes. Placement
checks and tier selection within a pool have separate costs.

Replicas share a role-change clock only when their cache layouts and routes
are interchangeable. [Directed conversions](../protocols/capability-negotiation.md#cache-schema)
let a decoder serve several producer pools. The placement projection spends
that decoder's sequence and backlog capacity once across all eligible pools.
The live planner charges Prefill compute to one producer pool and the
corresponding downstream demand to one reachable Decode pool. Shared
destinations receive the sum of their producers' assigned work and one
capacity budget. The router still acquires the actual lease at dispatch.
For a state-only model, each request occupies a state allocation regardless
of prompt length. Context limits and per-tier prompt budgets still apply.
When all handoff slots are occupied, an idle checkpoint can make one
tentative decode seat eligible. The directory checks the actual fit during
admission. Admin status continues to report physically free slots.

Prefill cost uses a projected resume cursor, including the final sampling
token, any required sliding-window replay and an eligible checkpoint in
the authorized scope. Admission probes the cache again after reservations.
The vision decision checks media against the replay-adjusted cursor.
Billing keeps the selected full-page hit count independent of replay and
of private state reuse.

Each prompt must fit the model context. The [incremental page charge](../concepts/quality-of-service.md#control-prefill-admission)
uses the physical workspace page count and any lower
`max_admitted_kv_pages` limit. Enabling a running quota for one group
does not impose a single prompt's context window on all groups combined.

### Vision admission

The router computes image demand once per queue insertion from the token
spans, counting each media ID once. A complete local KV hit can skip encoding.
Otherwise QoS checks the replica's [advertised row capacity](../protocols/control-plane.md#joining-and-changing-roles)
before pixel decoding. Each proposal consumes capacity in the same planning
pass. A busy replica can be bypassed for another eligible replica. When none
fits temporarily, the request stays in the ordinary Prefill queue with its
existing deadline. Text requests and smaller image requests can still proceed.

The router rechecks capacity before sending `PrepareVision`, including when a
tentative KV hit falls through. It holds the reservation through Vision readiness
and releases it with the Prefill scheduling charge, cancellation or recovery.
The common check compares row totals. When they would exceed capacity, a
digest index accounts for shared images across requests on that replica.
The node still enforces physical capacity while cancelled work drains.
A model adapter can configure the image cache size and retry policy.

### Selection hooks

The [selection hooks](../../crates/keel-qos/src/selection.rs) accept closures.
They run on the routing thread and should be bounded, deterministic and
nonblocking. No callbacks are installed by default.

| Method | Decision |
| --- | --- |
| `with_admission` | Reject unsupported work before queue insertion |
| `with_queue_rank` | Order ordinary Prefill work within a priority or tier, and queued Decode claims within a window. Equal Prefill ranks use cumulative age and then input order |
| `with_tier_rank` | Rank contending Prefill groups using normalized work and queue depth |
| `with_placement_score` | Score feasible Prefill placements and Decode candidates while retaining capacity and locality checks |
| `with_decode_matcher` | Assign at most one eligible seat per claim and one claim per seat |
| `with_cost_model` | Refine predicted service times for text, media, generation or transfers |
| `with_capacity_model` | Estimate normal and peak Decode concurrency within physical bounds |
| `with_rebalance_policy` | Veto or prioritize eligible replica moves |

Smaller selection keys win. A custom matcher gets the seat count and rows of
eligible seat indices in preference order. Invalid indices, repeated seats
or a result with the wrong length cause the whole window to use the default
matcher. Unmatched jobs can still use spare capacity during backfill.
The standalone `keel_scheduling::matching::match_claims` helper skips
out-of-range alternatives during both direct and alternating-path matching.
Prefill projection excludes a handoff route if its decoder list cannot be
resolved in full. This keeps each decoder paired with its own slot budget.
Policy hooks cannot change accounting state. The application installs a
separate [response policy](../concepts/prefix-caching.md#physical-isolation-and-logical-accounting).

## Prefill placement costs

The router maintains [producer reservations](../protocols/control-plane.md#prefill-progress)
by live lease and includes earlier proposals in the same sweep. It uses the
[rolling cost model](../concepts/quality-of-service.md#rolling-cost-windows)
to estimate when a new suffix can finish on a worker. At exponent 0.5 a
job of cost `q` finishes after each same-tier peer of cost `c` has received
`c` if `c <= q`, or `2 sqrt(c q) - q` otherwise. Other tiers consume up to
their remaining demand in proportion to the local shares. Issued rows
share one setup allowance and elapsed clock. Until the worker reports
completion, the router charges the time left in that estimate or, after
it expires, the measured overrun. The charge has a one-microsecond floor
so a busy replica cannot receive the idle placement preference.
The oldest current ready wait also sets a floor on insertion delay, capped
by one estimated launch of the reported next rows and remaining ready
work. Placement takes the maximum of this floor, the projected compute
delay and concurrent gathers. This avoids adding overlapping waits. A
worker with no ready rows contributes no such floor.

The worker learns the variable row cost from successful, single-member,
non-final prompt steps without auxiliary operations. The [sampling interval](engine.md#performance-feedback)
excludes the overlapping predecessor under lookahead.
The sample must fill the physical row budget to within one page of
alignment. A smaller chunk limit can leave the configured rate in use.
It removes fixed launch time and the multiplier already applied at dispatch.
The moving average gives the latest sample one eighth of the weight and
stays between 0.5 and 4 times nominal cost. Each sample is capped at twice
the current estimate before averaging. Thus one delayed ticket has bounded
influence while sustained differences between workers affect placement.

An idle dedicated worker charges only a one-microsecond tie break for
work outside its contiguous region. On a busy worker, filling
that region's share of the planning window or borrowing another region
costs at most the smaller of one step and the incoming work in the score.
All eligible workers can lend. Hybrid workers also price local continuation.
The score includes the incoming compute, uncovered wait, handoff and
projected generation work. It describes an estimate, not a reservation.
KV capacity, transport reachability, placement of Vision inputs, quota and
the downstream window still constrain admission.

The following optional fields default to zero in `[router.cost.default]` and
each profile. The default base cost is 15,000 ns per token.

| Field | Meaning |
| --- | --- |
| `prefill_setup_us` | Fixed launch allowance, separate from row service |
| `context_ns_per_128k` | Extra cost per token per 131,072 positions of context |
| `context_setup_ns_per_token` | Per-request cost for each token preceding the span |
| `late_ns_per_token`, `draft_ns_per_token` | Cost for the negotiated tail and optional draft seed |

The cost callback receives context and tail geometry. A custom estimator
can override placement time. Fairness and group meters always use the
dispatched row curve.

For hybrid Prefill, the baseline adds the work in microseconds multiplied
by the number of sharing streams and `interference_permille`, divided by
1,000. The product uses 128 bits. The final cost saturates at `u64::MAX`.

### Size-dependent Prefill rates

An optional `prefill_steps` table inside a compute profile describes a
change in processing rate with physical batch size. Without it, one row
curve prices the whole span. The following example uses illustrative values
to show the units.

```toml
[router.cost.default]
prefill_ns_per_token = 30000
context_ns_per_128k = 900
context_setup_ns_per_token = 10
prefill_setup_us = 20000

[router.cost.default.prefill_steps]
small_rows = 4096
large_rows = 16384
small_ns_per_token = 15000
```

All three step fields are required. Row thresholds must be positive and
strictly increasing. The small rate must be positive and no greater than
the configured full rate. The scheduler uses the small rate through
`small_rows`, then interpolates linearly to the calibrated full rate at
`large_rows`. The small rate also bounds the full rate from below.
The context slope stays fixed when the full rate changes.

For a managed prompt the router estimates complete steps at the worker's
physical row limit and prices the remaining tail at its own rate.
The caller prices the first launch. The estimator adds
`max(0, ceil(rows / max_batch_tokens) − 1) × prefill_setup_us` with
either flat or size-dependent rates. It integrates context work over
absolute positions and charges prefix setup and tail terms once.
The estimator assumes isolated placement before considering contention.
For a small request it also estimates the additional time of sharing
one launch with ready peers at all cursor positions, up to the physical
row limit. This bounds insertion delay from below and overlaps the
ordinary fluid wait. Loading peers contribute no ready rows.
Issued rows share the rate of their combined size.

At dispatch, the worker receives one additive curve selected by the
initial suffix size capped at the physical step limit. This keeps a
lease's service accounting independent of how often it is split.
Do not add a separate late or draft increment when those costs have
already been fitted into the launch and row coefficients.

Under `[router.cost]`, `gather_setup_us` adds a fixed delay per nonempty
owned transfer. `gather_bytes_per_us` sets its effective logical byte rate
and defaults to the remote transport rate. A positive
`local_gather_bytes_per_us` enables a locality probe at the first missing
page. Every required kind must have a reachable same-node source there.
Admission resolves the actual sources. Shared tickets pay once. These
settings leave handoff calibration independent.

## Decode placement costs

The heartbeat reports the age of the oldest ordered generation step.
If it exceeds both 100 ms and eight times the active batch cost from
the replica profile, the router adds the excess over the larger threshold
once to the projected service time. This covers a delayed first token
even when the generation rate is still unknown. For handoffs with the
same slot and KV availability, a progressing decoder ranks ahead of an
overdue one, including a borrowed peer. A lone overdue decoder remains
eligible. This preference neither cancels streams nor triggers recovery.
The next heartbeat with a fresh head clears the penalty.

The [placement estimator](../../crates/keel-qos/src/cost.rs) charges missing
full pages and the partial tail, plus one private state transfer for a handoff.
Each replicated kind costs one logical copy for gather and handoff. Identical
copies on independent rails can move concurrently. Sharded kinds sum the
participating ranks and a striped page occupies one rank group. Calibrate
`remote_bytes_per_us` and `local_bytes_per_us` with these logical bytes divided
by elapsed transfer time. Physical traffic counters and transport plans retain
the actual rank copies.

For an adaptive schedule, `K(B)` is the effective draft width at projected
occupancy `B`, including active streams, reservations, earlier seats in the
same placement pass and the incoming request. Engine width and verification
row limits apply. Above the final bound, `K(B) = 0`. Placement adds the
following estimate to the configured active Decode floor before comparing it
with measured TPOT.

```text
loss_us = ceil(decode_step_us * max(K(1) - K(B), 0) / (K(B) + 1))
        + (physical_members - B) * decode_member_us
```

This uses the ratio of possible outputs per round as a proxy for a width drop.
A 4-to-3 transition at 65 streams adds 1,250 µs to a 5,000 µs fixed term.
The observed TPOT absorbs any part of the loss already reflected in the live
sample. Reservations, prompt KV and the output horizon then apply as usual.
The score is a preference, so a sufficient prefix hit can still justify crossing
the threshold. The padding term uses the projected Verify, fused or ordinary
Decode bucket. It also applies to fixed widths. A live fifth proposal raises
the reference width for a four-proposal schedule. Both Draft and Verify
must support the projected fifth proposal. Later seats in the same pass
can fill padding already charged to the first seat. See
[speculative decoding](../concepts/speculative-decoding.md) for the capture
and width rules.

Decode placement also isolates context regimes bidirectionally using
`ReplicaState::effective_max_kv_tokens()` (the maximum of the replica's
reported `max_kv_tokens` and its active, reserved, and effective mean
context lengths) at the `32,768`-token boundary (both in
`QosPolicy::score_decode` and in remote-decode placement projection):

- When placing a long-context request (`prompt_tokens >= 32,768`) and a
  compatible non-pressured replica is idle (`effective_seqs == 0`) or
  already hosts long contexts (`effective_max_kv_tokens >= 32,768`), active
  short-context replicas (`effective_seqs > 0` and
  `effective_max_kv_tokens < 32,768`) are marked `regime_mismatch` so a long
  sequence does not drag short-context batches into long-context graphs.
- When placing a short-context request (`prompt_tokens < 32,768`) and a
  compatible non-pressured short or idle replica is available
  (`effective_max_kv_tokens < 32,768`), active long-context replicas
  (`effective_seqs > 0` and `effective_max_kv_tokens >= 32,768`) are marked
  `regime_mismatch` so short requests avoid occupying long-context replicas.
- `regime_mismatch` is a ranking preference rather than a rejection filter:
  idle replicas never mismatch, and when no matching-regime peer is available
  all compatible replicas remain eligible without starvation.

For multi-turn sessions, when at least half of the prompt's pages are already
resident locally on a Decode candidate (`local_pages / prompt_pages >= 0.5`)
and that replica has no KV pressure, is not overdue, is within its tier's TPOT
SLO, and does not cross a speculative width cliff, placement applies a bounded
prefix-affinity discount (`Estimator::prefix_affinity_discount_us`) reflecting
the transfer and cache-duplication cost of cold placement.

When a replica reports a positive live `effective_spec_width` `K`,
`decode_step_us` and `decode_member_us` scale `kv_ns_per_token` by `K + 1`
(normalized by expected committed tokens `1 + K * alpha` when
`accept_rate_permille` is present).

In `CalibratedCapacity`, `width_capacity` factors live `effective_spec_width`
and `accept_rate_permille` into measured profile lookup and analytical
marginal cost scaling for the active schedule interval. The ratio compares
`(K + 1) / (1 + K * alpha)` against the configured width at 60% aggregate
acceptance. A reported width with zero acceptance budgets all verification
rows for one committed token. Other intervals retain their configured costs.
When a measured `curve` is present on the active interval (`active >= 16`) and
live `tpot_us` stays below 85% of the target TPOT, `width_capacity` allows
EMA-damped bounded expansion above the static curve (up to 8 slots per step),
holds steady across the `[85%, 95%)` hysteresis deadband, halts expansion at
95%, immediately tightens above 100%, and never exceeds `physical_limit`.

## Calibration and replay

The router uses the coordinator endpoint's assigned `parallelism`. For a
direct registration it reads TP and PP from the engine receipt. Dimensions
that are absent default to one. A KV kind may have a different number of
participants without changing the worker's execution profile.

[Cost rules](../../crates/keel-qos/src/cost.rs) under `router.cost.profiles`
select by `model`, `role`, `engine`, `device`, `tp`, `pp`, `dcp` and named
`axes`. Each specified dimension must match, including each entry in
`axes`. Omitted selectors are wildcards. The most specific match wins with
declaration order as the tie breaker. Dimensions must be positive.

Each group can also declare `decode.profiles`. These measurements require
`tp`, `spec_width`, `max_context_tokens` and `preempt_batch`. Optional
`pp`, `dcp`, `axes`, `device` and `engine` use the same matching rule.
Within the most specific matching set, pick the smallest context bucket
that covers the mean active context. Above the sampled range use its
largest bucket. `queue_batch` defaults to the normal ceiling. An optional
`curve` holds ordered [concurrency, tokens per second per stream] pairs.
An invalid decreasing concurrency interval cannot supply an interpolated
limit. The estimator falls back to its service-time model for that interval.

For example, a managed master could use the following measured profile.
The values are illustrative.

```toml
[[router.cost.profiles]]
tp = 8
pp = 2
dcp = 4
axes = { experts = 16 }
device = "accelerator"
profile.decode_step_us = 3200

[[router.qos.groups]]
tier = "long"
[[router.qos.groups.decode.profiles]]
tp = 8
pp = 2
dcp = 4
axes = { experts = 16 }
device = "accelerator"
spec_width = 0
max_context_tokens = 131072
preempt_batch = 16
queue_batch = 24
```

Assign `QosPolicy.media_units` to a function of `MediaWork` for a custom
encoder. The default counts media tokens. The planner uses the same
function. A custom capacity estimator can operate without a speculative
width schedule. A `CostModel::transfer_us` hook receives destination kinds
and, for a handoff, the producer node, location and optional producer
snapshot. The hook can price layout conversion using the source and
destination geometry. It must remain bounded and perform no transfers.

`QosPlanner::project` accepts a clock instant, worker snapshots and demand for a
single compatible pool. Use one planner per independent replay pool. Call
`acknowledge_move` at the effective transition. The live adapter tracks the
individual pools and acknowledgments. See [offline workloads](../concepts/quality-of-service.md#compare-policies-offline).


## Live request transfer

The [loan API](../reference/admin-api.md#elastic-loan-operations) and
automatic enforcement share one movement owner. Operator loans are explicit
transactions even in observe mode. An in-place role change uses
[bounded evacuation slices](../design/elastic-prefill-decode.md#deferred-evacuation)
and per-request reservations. An independent incumbent can advance even if
another cannot move. Managed Step peers must agree on the execution identity,
exact resume, every rank's fixed page layout and the private state contract.
A generation cut also requires a portable output stage and a live writer.

The Link messages `router.elastic.command` and `router.elastic.receipt` use
version 2. Each operation binds the request, movement sequence, owner epoch,
physical lease, replica epoch, role generation, node and incarnation. The source
checks eligibility, reserves a separate pageable host region, freezes at
the committed cursor and seals the output stream. The publication fence
holds the parser after its worker completes, verifies epoch and retained
position, and wakes the original parser on a pre-seal thaw. The checkpoint includes
the engine manifest, private bytes, retained history, immutable prompt,
usage continuation, output factory inputs, parser and encoder state, and
unsent frames. Only the grant and cut summary travel through the router.

With an immediately reserved destination the target pulls the frozen KV
ranges through Fabric. Ownership advances one epoch after inactive import.
After a direct import rejection, a source with full host credit can
finish the reserved host copy. A direct-only checkpoint retries from its
retained source without borrowing extra host memory.
When no seat fits, the node copies KV into the tail of its reserved host
region before sealing the writer. A confirmed copy failure can then thaw
the incumbent. After sealing, a failed export or fallback copy terminates
the request without reopening the writer. Unconfirmed device access fences
the workload. The router commits the completed host checkpoint first, releases
the source through its normal terminal fence and queues a compact resume
reference. A parked checkpoint belongs to NodeMaster and survives an engine
role switch. Losing the hosting node can still terminate the request.

A matching Frozen receipt can cross a soft thaw request. A published cut
prevents the source from thawing and remains eligible under the original
pause deadline. The node gives a cancelled export or import the local
write fence grace period to settle, including confirmation of inactive
slot abort. Repeated cancellations keep the original clock. Expiry fences
node KV access and retains unresolved ownership for physical retirement.

Within each continuation lane, bounded resumes sort before unbounded ones,
then by original deadline, arrival, and request ID (with owner epoch and
move ID as internal tie-breakers). Each phase tries eligible resumes before fresh work and skips
blocked grants without changing their position. A new lease charges the
target. Rejected imports release the candidate and retry against the
immutable checkpoint under the same watchdog. Other seats can be tried
immediately. Rejected seats become eligible again after 100 ms without
requiring another capacity event. The parked path advances a
second epoch at the target commit. After `router.elastic.writer` v1 authorizes
the target session, Gateway accepts `ATTACH_WRITER` at the first missing
sequence. Replay and live frames use one FIFO. The engine grants priority
through the first advancing submission. The router retires the checkpoint
after confirmation or a terminal fence. Cancellation during a remote read
waits for the abort receipt or an independent transport fence. After commit
the ordinary lease cancellation applies even while attachment is pending.
A router disconnect during a live transfer fences the node against rebind.

Role publication waits for retirement of conflicting leases and the
matching node acknowledgement. Only the in-process role and scheduling
profile change. Physical memory remapping requires a separate
[extent drain](pages.md#fixed-page-extents).
