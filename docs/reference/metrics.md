# Metrics

Each snapshot has its own scope and clock. Record the observation time, model,
tier, listener, and sample count when comparing runs. The
[admin API](admin-api.md) serves these snapshots as JSON.

## Gateway delivery

`GET /admin/v1/delivery` covers the master's embedded gateway. A standalone
gateway exposes its local snapshot through `handler.delivery_metrics().snapshot()`.
The router does not merge these snapshots.

Each entry in `groups` reports cumulative counts and a rolling sample of up to
1,024 successful streams completed in the last 60 seconds. Each distribution
has `samples`, `p05`, `p50`, `p95`, `p99`, and `max`. Empty distributions return
null values. At most 64 named tiers of up to 128 bytes are tracked. Excess,
overlong, or unconfigured tiers in a configured set share the null tier.

| Field | Meaning |
| --- | --- |
| `started`, `active` | Requests entered and currently being handled |
| `completed_streams`, `completed_buffered` | Successful responses by output mode |
| `cancelled`, `failed` | Client cancellation and failed delivery, including stream errors after HTTP 200 |
| `rejected`, `abandoned` | Requests refused after probe creation and probes abandoned by the gateway |
| `recent_unaligned`, `recent_short_spans` | Missing rate samples in the same rolling window as `recent_streams` |
| `output_tail_us` | Time between the last visible write and successful stream completion |
| `recent_streams` | Completed streams in the retained window |
| `ttft_us` | Time from handler entry after reading the body to the first successful visible output write |
| `max_output_gap_us` | Distribution of each stream's longest interval between visible output writes |
| `output_tokens_per_second` | Distribution of individual stream delivery rates at the gateway socket |
| `unaligned_streams` | A visible frame could not be mapped exactly to source tokens |
| `insufficient_span_streams` | Aligned stream with no positive first-to-last output interval |

Coverage is `output_tokens_per_second.samples / recent_streams`. Leave the
ratio undefined for an empty window. Unaligned output can reflect a non-text
event, a buffered token limit, a missing piece or a piece boundary. Compare
the distribution by output length and API surface before extrapolating.

For one stream, divide the source tokens written **after** the first visible
frame by the seconds between the first and last visible writes. For example,
frames carrying 4, 3, and 2 tokens at 20, 35, and 70 ms give 100 tokens/s,
20 ms to first output, and a 35 ms maximum gap. Control frames contribute no
tokens. Unaligned streams and streams without a measurable interval contribute
no rate sample. The socket measurement excludes subsequent network and
client rendering time. See [DeliveryMetrics](../../crates/keel-gateway/src/delivery.rs).

Stream access records also report `output_tail_us`, the time from the last
visible write to completion, failure or cancellation. It is absent if no
visible output was written. Control frames and error frames do not reset
this clock. A stream that falls silent after its first token can have a long
tail even without a second visible write. Both the tail and the longest
inter-write gap count toward `slow_output_gap_ms`. The histogram
`keel_generation_output_tail_seconds` includes unsuccessful streams. The rolling
delivery percentiles and token rate retain their visible-write boundaries.

Gateway terminal events include `top_logprobs` when the job requests token
scores. Zero requests the sampled token's score alone. No token IDs or raw
scores are recorded in this field.

## Cluster activity

`GET /admin/v1/cluster` reports `group_load` by model and tier. Divide the two
window token counts by `window_seconds` only when it is positive. The window
covers up to ten complete seconds.

| Counter or gauge | Interpretation |
| --- | --- |
| `window_prefill_submitted_tokens` | Prefill work grouped by receipt of the worker heartbeat |
| `window_finished_tokens` | All generated tokens of successful requests, including the first, grouped by finish time |
| `prefill_submitted_tokens`, `prefill_completed_tokens`, `prefill_aborted_tokens` | Execution reports from registered replicas |
| `completed_generations`, `generated_tokens` | Successful generations and output tokens counted by the router |
| `prefill_queued`, `decode_queued`, `oldest_queue_wait_ms` | Current queue sizes and longest accumulated wait among queued requests |
| `prefill_awaiting_first`, `prefill_oldest_ready_ms` | Ready tier members awaiting their first turn and the longest current service wait across ready members |
| `prefill_queue_bytes`, `prefill_queue_pinned_pages` | Queued payload and retained prefix capacity |
| `prefill_queue_rejected`, `prefill_timeouts`, `decode_timeouts` | Admission refusals and expirations |
| `prefill_queue_cancels`, `decode_queue_cancels` | Cancellations received during each queue stage |
| `unbound_prefills` | Admitted prompts still awaiting a decode binding |
| `degraded_decode_admissions` | New decode leases admitted beyond the normal limit |

A long response can appear entirely in its last second of cluster accounting.
Use the delivery snapshot to investigate a slow stream. A degraded admission
records a policy decision. Check delivery rates to identify actual slowdowns.

Each replica entry under `nodes[].replicas[]` in `GET /admin/v1/cluster` also
reports `free_handoff_slots`, `retained_checkpoints` and `arenas`. Each arena
row reports one workspace kind's per-rank `capacity_bytes`, `reserved_bytes`,
`valid_bytes`, `largest_free` (largest free span in bytes) and
`evacuating_bytes`. Evacuating bytes remain reserved. An empty arena list
indicates a fixed workspace. At node level, `unfenced_operations` counts
unresolved holds after loss of the executing peer. See
[transport fencing](../architecture/fault-tolerance.md#node-loss-and-retry-boundaries).

The `sched` object contains local scheduling telemetry.

| Field | Meaning |
| --- | --- |
| `prefill_remaining_tokens` | Sum of outstanding rows on live producer leases, including rows already submitted |
| `prefill_in_flight_tokens` | Submitted rows awaiting completion in the latest accepted progress reports |
| `prefill_loading` | Live producers waiting for inputs on this replica |
| `host_draft_required` | Whether any attached component requires host draft tokens before verification. Check `execution.features` on the replica for negotiated backend features |
| `spec_pipeline_depth_max` | Peak concurrent in-flight speculative steps (`SpecDraft` + `SpecVerify`) observed on this replica |
| `gap_d2v_ema_us` | Exponentially smoothed host gap (µs) between `SpecDraft` completion and `SpecVerify` submission (`0` when pipelined back-to-back) |
| `prefill_ready_shallow`, `prefill_ready_intermediate`, `prefill_ready_deep` | Ready cursor histogram from accepted progress reports. These counters only describe load and have no effect on packing, cost or routing |
| `prefill_oldest_ready_ms` | Longest reported wait since readiness or the last prompt completion |
| `prefill_next_rows` | Ready demand capped by the physical step limit before packing and eligibility checks. Zero when no prompt is ready |
| `prefill_in_flight_elapsed_us` | Elapsed host time of the oldest outstanding prompt ticket at sampling |
| `decode_head_elapsed_us` | Age of the ordered Decode, SpecDraft or SpecVerify head when sampled. Zero while idle or when another mode leads. Independent auxiliary work does not advance this clock. See [Decode placement](../components/qos.md#decode-placement-costs). |
| `prefill_timing` | Row cost multiplier in permille and accepted sample count. Zero samples selects nominal cost |
| `prefill_coalesce_waits` | Number of [idle prompt windows](../components/engine.md#prefill-submission-and-packing) opened. A deadline counts once across polls. |
| `handoff_coalesce_waits` | Number of [idle handoff windows](../concepts/speculative-decoding.md#coalescing) opened. Polling an armed deadline and bypassing an expired handoff window add no waits. |
| `ops_only_batches` | Standalone ops-only `StepSubmit` submissions without an execution step |
| `piggybacked_ops_batches` | Execution-step `StepSubmit` submissions that carried piggybacked `SlotOp`s |

Wait gauges include a Prefill command blocked on Link until the send is accepted.
Such a request contributes to `prefill_wait_ms` and `oldest_queue_wait_ms` after it
leaves `prefill_queued`.

## Prefill planning

The cluster snapshot exposes `prefill_planning` for each configured tier. Counters
measure evaluations. A queued job can contribute on successive sweeps.

| Field | Interpretation |
| --- | --- |
| `no_route` | No compatible Prefill workspace in the inspected pool |
| `prefill_full` | No available Prefill sequence, page allowance or Vision position |
| `quota_blocked` | Running tier ceilings or reservations restricted placement |
| `handoff_blocked` | Downstream window closed or a compatible decoder could not fit the handoff |
| `proposed` | Candidate selected, subject to a live lease check |
| `last_sample` | Latest sampled proposal, null by default |

Set `router.qos.trace_every` to a positive N to retain every Nth proposal per tier,
replacing the previous sample. The sample contains a request ID, proposed replica and
optional Decode target, the wait-for-Decode flag and estimated microseconds for queued
work, Prefill including Vision, gather and downstream service including handoff.
`queued_work_us` covers the full backlog. `insertion_us` estimates
other work before completion of the new suffix, including residual
issued compute (`in_flight_us`). The `resource.usage[].submitted_ns`
counter measures the cumulative estimated row cost submitted for a
replica and group, independently of the raw row counters. The corresponding
`qos.proposal` fields are `predicted_queued_work_us`, `predicted_insertion_us`
and `predicted_in_flight_us`. These intervals overlap.
`wait_us` records accumulated queue age. Samples omit billing identities, prompts and token IDs.

## KV cache accounting

`GET /admin/v1/cluster` includes three router-owned arrays (`cache_pools`,
`cache_usage`, and `history`). The counters
start at process startup and the gauges describe the current state.
Subtract two counter snapshots from the same process to measure a window.
Restoring history restores no traffic counters.

### Physical pools (`cache_pools`)

Each live pool reports its ID, downstream `next`, tier and contributing node
IDs. The `occupancy` rows report each component kind's writable quota, used
and available slots. Node, parked and evacuating counts describe the whole
pool and repeat across kinds. Adding slots from different kinds or tiers
does not measure token capacity. A workspace temporarily lacking regions
during recovery has no occupancy row.

The `reclaim` counters belong to the source pool. `scans` counts reclaim
passes, `nodes_scanned` counts LRU candidates, `blocked` counts passes
requiring space downstream, and `pages_removed` counts logical removals
during those passes, including early deletion and downstream work.
`moves_planned` counts component copies, while `tickets_started`,
`tickets_committed` and `tickets_aborted` count native transactions across
all source nodes. Planned copies can fail. An administrative evacuation and
a request frontier move have separate accounting. Compare snapshots for the
same pool within one master epoch.

The `reclaim.eviction` counters describe the [optional retention policy](../design/kv-eviction-policy.md).
Each source pool counts its own decisions, including nested and allocation-time
reclaim. The same values are available through `Directory::eviction_stats` and
`LocalCache::eviction_stats`.

| Counter | Unit |
| --- | --- |
| `policy_evaluations` | Nonterminal candidates evaluated, including retries |
| `discard_requests` | Decisions returning `TryDiscard` |
| `discard_redundant` | Requests with no stationary source owner left, including stale memberships |
| `discard_leaves`, `discard_pages` | Early logical deletions in segments and pages respectively |
| `discard_fallbacks` | Requests returned to normal reclaim due to descendants, other pools or physical access |

Each request increments exactly one of `discard_redundant`, `discard_leaves`
and `discard_fallbacks`. A redundant membership can release zero slots.
Measure write-back bytes separately since a normal move can be a relabel
or backup promotion.

`reclaim.moves_in_flight` is the current number of reserved component
copies. A native ticket may cover several copies and several source nodes.
Its reservations remain charged until its last sub-ticket finishes.
For [write-back pressure](../architecture/kv-cache.md#write-back-pressure),
compare deltas over the same window.

| Metric | Interpretation |
| --- | --- |
| `keel_kv_reclaim_window_full_total` | Passes deferred by the outstanding copy or ticket limit |
| `keel_kv_reclaim_backoffs_total` | Cooldowns started after unconfirmed reclaim transfers |
| `keel_kv_reclaim_paused_total` | Passes skipped during cooldown or while failed work drains |
| `keel_transport_background_rejected_total` | Background subset of `keel_transport_admission_rejected_total`, including peer submissions. Subtract it from total admission rejections to measure foreground rejections on that fabric. |

### cache_usage

Each [group](../../crates/keel-router/src/usage.rs) identifies a model,
tier and optional billing domain. The router keeps up to 256 combinations.
Any further combination or label exceeding 128 bytes shares the
`overflow = true` group. There are no per-user or per-salt labels.

| Fields | Meaning |
| --- | --- |
| `admitted`, `inflight`, `completed`, `failed`, `cancelled` | First physical admission, live gauge and mutually exclusive terminal counts. Queue-only rejections are excluded. |
| `retries`, `dispatch_failures` | Additional physical admissions and prefill send failures |
| `observations`, `commits`, `finishes` | History probes, first accepted dispatches and policy cleanup calls. Probes can repeat under backpressure. |
| `prompt_tokens`, `physical_tokens`, `best_candidate_tokens` | Successful input volume, selected physical hit and best eligible candidate hit in tokens |
| `history_requests`, `history_tokens` | Successful requests with a known observation, including misses, and total fresh history tokens |
| `cached_tokens` | Final cache credit reported for successful requests |
| `gap_tokens` | Sum of positive best-minus-selected token differences per successful request |
| `dropped_extensions` | Successful requests with missing or inconsistent continuation key counts |

Token counters count the final attempt of each completed request once.
Divide the cached or physical token delta by the prompt token delta when
the denominator is positive. The gap is a placement diagnostic and cannot
measure replay or actual prefill computation. Use the submission counters
for physical service accounting.

For each of `stage`, `observe`, `commit` and `finish`, the suffixes
`_ns` and `_max_ns` give total and peak hook time on the router thread.
`_p50_ns` and `_p99_ns` report nearest-rank upper bounds from 65 fixed
power-of-two buckets, or zero for no samples. These are lifetime quantiles.
They exclude worker key generation and transport latency.

### history

The [billing policy](../../crates/keel-billing/src/lib.rs) reports
one row per named domain plus the unnamed default. Limits on all domains
together still apply.

| Fields | Meaning |
| --- | --- |
| `partitions`, `records`, `pages` | Live scopes, ranges and logical blocks |
| `active_bytes`, `allocated_bytes` | [Live eviction charge and allocated index capacity](../components/pages.md#index-memory-and-pressure), in bytes |
| `pending_requests`, `pending_bytes` | Requests holding staged or continuation keys and their deduplicated vector capacity |
| `max_pages`, `max_records`, `max_bytes` | Effective domain limits. Null bytes means no byte limit. |
| `global_max_bytes`, `max_pending_bytes` | Shared active and pending byte limits. Do not sum these fields across domains. |
| `reclaim_pending`, `global_pressure` | Local recovery work outstanding and aggregate capacity currently exceeded |
| `expired_pages`, `expired_records` | Removed by retention maintenance |
| `evicted_pages`, `evicted_records`, `trimmed_pages` | Removed by capacity pressure or explicit administrative trim |
| `pressure_skips`, `continuation_skips` | History writes bypassed under pressure and rejected continuation updates |
| `prepared_chains`, `local_chains` | Accepted worker key chains and chains computed on the router after missing or stale hints |
| `restored_pages`, `restored_bytes`, `restore_ms` | Blocks retained at startup, encoded domain stream bytes and decode time in milliseconds, excluding the shared file header and footer |

### Per-request publication diagnostics

For each managed prefill, compare `router.dispatched.directory_pages`
(the full chain seen at admission), `usable_pages` (after boundary checks)
and `matched_pages` (the actual lease). `prefix_limit` is `none`,
`retry_local_only`, `policy_limit`, `boundary` or `unreachable`.
`writer_pending` indicates a competing branch still present on dispatch.
`frontier_capture` records permission to save state. Queue events identify
`prefix_writer` and `gather_budget` waits.

Compare `queued_directory_pages` at enqueue with `directory_pages` at
admission. For an incomplete directory hit, `first_absent_page` is the
zero-based index of the first absent full page. `prefix_gap` describes the
directory before this attempt claims a writer slot.

| Value | Interpretation |
| --- | --- |
| `complete` | All full pages are present, possibly none. A partial tail can still need computation. |
| `same_writer`, `branch_writer` | A producer is publishing the missing page. The final full-page key agrees or differs, respectively. |
| `evicted` | Last-pool reclaim removed a segment starting with this page. |
| `diverged` | The matched parent has a live continuation along another path. |
| `absent` | No more specific evidence is available. |

Each directory keeps up to 4,096 eviction heads after its first leaf
eviction. A bucket collision replaces the older key. Republication clears
the evidence. A missing marker cannot rule out eviction. Neither page
keys nor prompt text appear in these diagnostics. Cache admission and
billing ignore eviction markers.

For the first output path, compare the wall-clock timestamps
`decode_activated_us`, `first_parse_us`, `first_publish_us` and
`response_opened_us` on the request summary with the gateway's visible write.
The node can prepare the parser and accept handoff data concurrently.
`parse_queue_us` measures the local delay between append and worker start.
See the [node records](../components/node.md) for the Prefill ticket
intervals and transfer boundaries. A deferred or filtered token may
contribute no visible bytes.

The first rejected seal range of an attempt emits `router.seal_rejected`
with the lease, attempt, zero-based page index, accepted depth and reason.
`router.terminal` reports `directory_pages`, `prefix_limit` and
`published_pages` for the final attempt. This depth includes inherited
pages and confirmed extensions across prefill and decode. It measures the
highest confirmed contiguous depth, independent of subsequent eviction.
`first_rejected_page` and `seal_reject` appear on rejection. Successful
generation can still report `CanonicalConflict` and finish privately.

`kv_workspace_backups_retained_total` counts newly retained fixed-size
components. `kv_workspace_backup_hits_total` counts component reads from
[workspace backups](../components/pages.md#read-only-workspace-copies)
at successful directory admission. Both use component slots as units.

### Per-request frontier diagnostics

Join `router.dispatched` to `router.frontier_read` by request and lease.
Dispatch reports `prompt_tokens`, `protected_end`, `p_minus_r`, `restore_cursor`,
planned `restored_rows`, `restored_group_mask` and `prefix_replay_tokens`
below the protected watermark. `zero_prefix_replay` means a matched prefix has neither a snapshot
nor a rewind. `frontier_selected` records intent. With a pending read,
`frontier_hit` arrives on its receipt and only a successful one counts.
Without a read, dispatch records a miss. `frontier_source` distinguishes
eligible tiers, no complete page, disabled or clamped capture, short prefix,
empty anchor and no usable candidate. `frontier_anchor_candidates` counts
records in the matching bucket before verification. The recent eviction
flag covers the last 8192 evicted anchor references per directory. It is
evidence of turnover, as another branch may have shared that anchor.
No user text, page keys, token IDs or scope identifiers are exposed.
`replay_rows_prefix` records extra rows below the initial logit cut apart
from alignment rounding. Full-hit read-only rows can overlap it.

### Request frontiers (`frontier_metrics`)

`GET /admin/v1/cluster` exposes `frontier_metrics` (aggregated across cache
domains; standalone replicas expose the same snapshot via
`LocalCache::frontier_metrics()`). Executed hit counters increment only after
physical frontier/tail loads succeed—never on a projected plan that fell back
to `R`.

| Fields | Meaning |
| --- | --- |
| `full_page_hits`, `generated_pages_sealed` | Reused sealed full pages and newly sealed generated full pages |
| `partial_page_hits_private_tail`, `partial_page_hits_sealed_fork` | Executed partial-page copies from a Frontier Group's private tail vs plane-aware clones from an older branch's sealed full page |
| `exact_frontier_hits_host_local`, `exact_frontier_hits_host_pool` | Executed exact frontier restores by source host tier |
| `clipped_frontier_hits_host_local`, `clipped_frontier_hits_host_pool` | Executed clipped branch frontier restores by source host tier |
| `restored_rows` | Array of 32 cumulative row counts indexed by [negotiated group order](../architecture/kv-cache.md#restore-policy). Interpret merged positions together only across compatible group definitions. |
| `skipped_saves_disabled`, `skipped_saves_capacity_exhausted`, `skipped_saves_backpressure`, `skipped_saves_no_staging`, `skipped_saves_trim_mismatch`, `skipped_saves_canonical_conflict` | Skipped optional frontier saves broken down by reason |
| `replay_rows_tail`, `replay_rows_alignment`, `replay_rows_prefix`, `replay_rows_read_only_full_hit` | Physical replay rows broken down by reason (unmatched suffix, cursor alignment, prefix replay and overlapping `P == R` coverage) |
| `transferred_payload_bytes` | Actual transferred frontier/tail payload bytes (tracked separately from selected rows) |
| `allocated_frontier_bytes_host_local`, `allocated_frontier_bytes_host_pool` | Host frontier arena bytes per tier for currently registered pools. Retired nodes leave this gauge even when a transfer fence is pending. |
| `allocated_frontier_groups_host_local`, `allocated_frontier_groups_host_pool` | Total group capacity per tier for the same registered pools |
| `optional_load_failures_recovered` | Optional frontier/tail load failures cleanly fenced and replanned from the protected prefix |
| `mandatory_pd_in_flight`, `optional_frontier_in_flight`, `mandatory_pd_completed`, `optional_frontier_completed`, `mandatory_pd_queue_time_us_total`, `optional_frontier_queue_time_us_total` | Live transfer concurrency, completed counts, and cumulative queue wait (µs) for `MandatoryPd` vs `OptionalFrontier` lanes |
| `directory.*` | Embedded `FrontierDirectory` reservation, publication, invalidation, eviction, move, and pin counters |

## Tokenization cache

`GET /admin/v1/chunk-cache` reports directory entries, budget and used bytes,
log bytes, router epoch, and revision. Compare a worker's `applied_revision`
with the directory revision in the same epoch. Check its capacity and pending
activity before interpreting a low hit rate. These entries store tokenization
results independently of [model KV pages](../architecture/kv-cache.md).

## Runtime resources

The cluster status response groups `runtime_resources` by node. A managed snapshot identifies the workspace, available permits and step telemetry. A request snapshot reports its tier, remaining permits, reservations, last accepted pressure sample and last request usage. Its step telemetry is absent. Pressure is advisory and carries incarnation, sequence and interval. A missing field indicates an unavailable measurement.

`predicted_tokens` measures the contiguous soft-index match before admission. The engine reports actual cached and replayed tokens in `last_usage` when available. The billing policy observes its own history at dispatch. Neither predicted locality nor a native event can authorize a copy or credit a bill.

## Prometheus scraping

Scrape `GET /metrics` once per master. All exported Prometheus metric names
carry the `keel_` prefix. On registry-emitted series, the `source` label
identifies the process that took each measurement; the master-only
`keel_history_*` series are appended directly by the master admin handler
without a `source` label. Forwarded snapshots refresh every
five seconds and expire after 30 seconds without a complete update.
A missing series indicates missing data or an unobserved event. Compare
[telemetry delivery](../protocols/telemetry.md) and history health when
interpreting the counters.

| Prefix or name | Meaning |
| --- | --- |
| `keel_http_requests_total`, `keel_http_{completed,rejected,failed,cancelled,abandoned}_total` | Gateway terminal records processed locally. Include counting and early errors. |
| `keel_http_requests_active` | Active local gateway exchanges retained in the index |
| `keel_http_request_duration_seconds` | HTTP start through termination |
| `keel_generation_{ttft,first_frame,max_output_gap,output_tail}_seconds` | Socket observations, including partial samples when measurable |
| `keel_generation_delivery_tokens_per_second` | Distribution of measurable individual stream rates |
| `keel_generation_{successful,measured,unaligned}_streams_total` | Successful streaming terminals and same-population TPS coverage |
| `keel_http_failed_after_200_total`, `keel_generation_visible_stalls_total` | Failed HTTP 200 streams and visible-output stall incidents |
| `keel_stream_{parse_rejections,retries,discarded_tokens}_total` | Parser rejections, retry requests and rewound tokens on the reporting node |
| `keel_generation_visible_output_tokens_total` | Count of aligned, successfully written visible tokens |
| `keel_preprocess_duration_seconds`, `keel_tokenize_duration_seconds` | Worker preparation and tokenization time |
| `keel_elastic_loan_accepted_total`, `keel_elastic_loan_veto_total` | Accepted operator loans and rejected placement checks on submission |
| `keel_elastic_automatic_loans_total` | Automatic placement operations added to the loan journal |
| `keel_elastic_reservations_total`, `keel_elastic_freeze_total` | Requests entering preflight and requests sent to the freeze barrier |
| `keel_elastic_checkpoint_bytes_total` | Staged checkpoint bytes reported to the router. Direct transfers exclude explicitly mapped KV ranges from staging. |
| `keel_elastic_import_bytes_total` | Fabric payload bytes submitted by importing nodes, including retries |
| `keel_elastic_import_retries_total`, `keel_elastic_committed_total` | Requeued imports and ownership commits |
| `keel_elastic_parked_requests`, `keel_elastic_reserved_bytes` | Current parked owners and reserved source staging bytes |
| `keel_elastic_pause_seconds` | Distribution from movement planning to a resumed execution receipt, including queue and import time |
| `keel_router_prefill_queue_duration_seconds` | Wait on an accepted prefill dispatch |
| `keel_router_pending_leads` | Requests awaiting speculative decoder placement, including queued progress and capacity retries |
| `keel_router_decode_reservations_total` | Early decoder reservations, including commands cancelled before delivery |
| `keel_router_pull_after_reservation_total` | Completed prompts queued for pull while an early binding was still present at completion. These can include local rollbacks without a network transfer. |
| `keel_router_vision_capacity_blocks_total` | Transitions into a Vision slot or embedding capacity wait before pixel decode. A request can enter this state multiple times. |
| `keel_link_bulk_reply_full_total` | Bulk replies that hit the normal send limit and required a small error reply |
| `keel_link_heartbeat_skipped_total` | Ping or Pong probes skipped before transmission because the writer was blocked |
| `keel_link_required_frame_rejected_total` | Mandatory frames that failed admission after a flush and caused a session failure |
| `keel_node_vision_reservation_waits_total` | Requests that started waiting for a replica embedding reservation after pixel decode |
| `keel_engine_depth2_attempted_total`, `keel_engine_depth2_reject_<reason>_total` | Producer probes and rejected attempts, including repeated probes and abandoned assembly |
| `keel_engine_depth2_launched_total`, `keel_engine_depth2_submitted_total` | Two names for the same successful dependent submissions. Use one series. |
| `keel_engine_spec_verify_steps_total` | Completed Verify or fused tickets with at least one non-aborted member with delivered output and positive tested width |
| `keel_engine_spec_{suffix,neural}_members_total` | Verified member rounds per source. Divide suffix rounds by both sources combined for the realized host share |
| `keel_engine_spec_{suffix,neural}_tested_tokens_total`, `keel_engine_spec_{suffix,neural}_accepted_tokens_total` | Accepted divided by tested gives source acceptance. Divide accepted by member rounds for mean accepted length. Tested counts the selected width, including positions unused after an early stop. Missing, misaligned or inconsistent feedback falls back to planned width. Zero tested width contributes nothing. A displaced neural proposal contributes no tested tokens. Counts include host cursor work, which [adaptive selection](../concepts/speculative-decoding.md#adaptive-suffix-selection) excludes from its evidence. Compare both sources together to assess a policy because the selection changes the population for each rate |
| `keel_engine_suffix_draft_skips_total` | Submitted all-hit Verify tickets replacing a fresh Draft or fused turn |
| `keel_engine_suffix_verify_overrides_total` | Members replaced at paired Verify submission, excluding proposals staged while planning Draft. Counts published overrides even if verification subsequently fails |
| `keel_engine_suffix_depth2_rejected_total` | Members skipped for pending proposals or when all eligible members wait for a suffix continuation, including [adaptive fused probes](../concepts/speculative-decoding.md#adaptive-suffix-selection). Counted per probe |
| `keel_engine_ring_full_total` | Full publication attempts. With no tickets outstanding, the replica arms retries at 125, 250, 500 and then 1,000 µs until publication succeeds. |
| `keel_engine_step_duration_seconds` | Submission through host completion, one sample per measured ticket |
| `keel_observability_{events,dropped,writer_errors}_total` | Processed records, enqueue loss and output errors |
| `keel_observability_output_{byte_limit,channel}_total` | Records rejected by the output byte budget or bounded channel |
| `keel_observability_output_{terminals,incidents}_total` | Terminal and incident records lost on output. A record can belong to both categories. |
| `keel_observability_output_{file_us,stderr_us,flush_us,batches}_total` | Cumulative file serialization and write time, console time, flush time and processed batches |
| `keel_observability_output_last_output_drop_us` | Unix microseconds of the most recent failed output enqueue, zero until the first loss |
| `keel_observability_output_dropped_total`, `keel_observability_output_queue_bytes` | Records dropped before file or console output, and estimated queue bytes |
| `keel_history_{written,dropped,write_errors,read_errors,spool_errors,read_rejections}_total` | Master-only storage and read-queue outcomes (no `source` label) |
| `keel_history_{queued_bytes,pending_disk_bytes,last_success_us,reader_alive,writer_alive}` | Master-only writer backlog, last successful insert timestamp (µs), and worker liveness (no `source` label) |
| `keel_otlp_{exports,export_errors,dropped}_total` | Successful batches, rejected batches and records dropped before export |

Sampled `engine.decode_step` events report logical members (`actual_B`),
estimated physical members (`bucket_B`), proposal width (`draft_K`) and
requested Verify rows per member (`target_VW`). The last field is zero on
Draft and one on ordinary Decode. Actual graph selection and ragged row
allocation require engine feedback.

Sampled `engine.prefill_step` events identify the first prefill member and
record the entire ticket. Tickets taking at least one second emit
`engine.slow_step` instead. Both report `tickets_ahead` at submission,
`prefill_rows`, the overlapping `late_rows` subset and `auxiliary_ops`. The duration
includes outstanding work, IPC and completion polling. Overlapping ticket
durations cannot be added to estimate GPU busy time. Slow ordered tickets
also report `ordered_head_us` from the later of submission or the previous
ordered completion to this completion. A slow verify queued behind a slow
draft can have a short head interval. Both measurements include host
scheduling and completion polling.

Duration and delivery rate histograms have cumulative `_bucket` series,
`_sum` and `_count`. For a fleet percentile apply `rate` to each bucket and
aggregate by `le` before using `histogram_quantile`. The existing rolling
delivery endpoint retains its successful-stream window. See
[example queries and alerts](../../deploy/observability/README.md).
