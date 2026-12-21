# Speculative decoding

Speculative decoding lets a draft model propose several continuations and the target model verify them together. The [replica](../components/engine.md) schedules the two operations separately. The engine owns the draft buffer, verification algorithm, and device-side state. The router can reserve capacity without choosing individual draft tokens.

## One speculative round

Suppose the next committed KV position is 200 and the draft width `K` is 4. The replica has already received a sample that can serve as the next input.

| Step | Input source | Possible outcome |
| --- | --- | --- |
| `SpecDraft` | `UseLastSampled` | Propose four tokens. The committed cursor stays at 200. |
| `SpecVerify` | `UseDraftBuffer` | Accept two proposals and emit a correction. The cursor reaches 203. |
| Next `SpecDraft` | `UseLastSampled` | Start from the correction at the new cursor. |

Draft tokens remain provisional. The engine can return them to host components without publishing them to the stream. The output of verification may contain up to `K + 1` tokens, including an extra target sample when all proposals pass. The count of accepted proposals excludes that extra sample.

The replica processes the actual returned tokens and absolute `committed_pos`. It clears the draft state on verification. If a stop condition or output limit ends generation early, only the valid prefix goes to the output parser. A retry discards any draft and verification state from the previous epoch.

## CPU suffix proposals

The CLI reads `KEEL_SUFFIX_DRAFT_MAX_TOKENS` at startup, defaulting to `5` for
step-mode deployments (`0`, `false`, `no`, or `off` disables it). Embedded
hosts pass `keel_engine::SpeculationOptions` to `Serving::speculation` or
`Replica::set_speculation` (where `suffix_max_tokens` defaults to `0`). A
service override applies to every managed replica, including cold rebuilds.
Without it the launcher's per-replica settings take effect. To adjust only
`suffix_max_tokens` call `Replica::set_suffix_draft_max_tokens`. This option
uses the existing split speculative schedule and requires
[host Verify](../protocols/engine-extensions.md#host-verify). The Rust mock
supports this contract. Engines that only accept chained proposals continue to
run neural Draft.

To request longer copies, set the host limit above the neural width and
select an engine that advertises the extra capacity. The replica widens a
complete host batch only during a sustained copy. Each member must have
accepted at least the requested number of proposals in consecutive full
host blocks immediately before this step. Bonus target samples do not count.
A partial acceptance or intervening neural output ends the run.
Each member also needs a sufficiently long match,
output budget, context space and mapped pages. The full batch must fit the
row limit. Strict graph plans, explicit row targets and partial hits keep the
scheduled width. The component views and tentative cursor advances include
all selected rows. A deferred or unpublished step restores each pending
proposal and its width.

The replica indexes up to 65,536 committed text tokens. For prompts longer
than that, it retains the first 16,384 prompt tokens and a rolling 49,152
token tail separately. Builds for prompts of at least 2,048 tokens run
asynchronously. A nonempty physical tenant also has a shared ring of
131,072 generated tokens and separators, with up to 64 rings per replica.
A new stream or retry separates runs. The ring contains engine output,
which a later stream validation decision may trim or retry.

All three indices probe keys of length eight down to four, longest first,
with a bounded chain walk in recency order. A minimum above eight uses
the eight-token key and checks the full requested span up to twelve.
Matches, the `K` successors and continuation lookahead stay within one
window or ring segment. A continuation requires another `K` tokens
after the bonus anchor. Local proposals take precedence over shared ones.

A fresh turn needs five matching tokens per member to skip Draft, with
a minimum of six for the shared ring. Paired Verify overrides and partial
hits on a split Draft require six. A split Draft can retry short hits at
the mixed minimum to find an earlier occurrence or shared continuation.
Partial hits leave a strict Draft or fused Decode intact. Host grammar
cursors, including self-loops, are excluded from all suffix proposals.
Every proposal needs room for `K + 1` output and context tokens. The engine
still verifies all tokens, applies sampling and enforces termination.

### Adaptive suffix selection

The default policy is static. Set `KEEL_SUFFIX_POLICY=adaptive` at CLI startup
or `SpeculationOptions::adaptive_suffix` in an embedded host to opt in. The
policy changes only the source of a complete proposal. It cannot inspect the
current random draft when making this choice. Target sampling, constraints,
the negotiated width and rollback rules are unchanged.

For each request, a positive-width Verify discounts both sources' accepted
and tested counts by 7/8, then adds the actual counts to the verified
source. Aborted results and host grammar cursors do not train the policy.
The effective width follows the [source counters](../reference/metrics.md).
The state belongs to the sequence, survives asynchronous index installation
and resets on retry. Staging and failed submissions spend no evidence.

The estimate for each source is `m = (accepted + a) / (tested + 4)` with
spread `v = m (1 - m) / (tested + 5)`. Neural uses `a = 2`. For suffix,
subtract up to a quarter token from that prior success mass, scaled by
temperature and top-p each clipped to [0, 1]. Top-k of one removes this
adjustment. This is a discounted Beta approximation. Positions in a prefix
are dependent and source selection affects which outcomes are observed.
The spread is a guide to exploration, without a coverage guarantee.

At proposed width K, approximate expected accepted length by `K m`. A mixed
turn gives no credit for saving Draft. A complete rewrite allows a margin
of `(1 + K m_neural) / 8` per member, assuming one eighth of a round is
recoverable. This fraction is a heuristic for the critical path.
When the neural advantage exceeds that margin plus
`2 K sqrt(v_suffix + v_neural)`, require twelve matching tokens. One zero
suffix result adds one to the base minimum. Two nearby zero results also
require twelve. A twelve-token match can always compete.

Without suffix evidence, immediately after full acceptance at least as wide
as the proposal, or after eight generated tokens without a scored suffix,
the base minima apply. Progress includes ordinary Decode and unscored
Verify. A stale zero cannot combine with a new miss after this interval.
Waiting for a predicted continuation behind a host Verify also requires a
preceding full-width success and space for two rounds of `K + 1` tokens.

During sustained fused Decode, each retiring ticket commits a prefix while
the dependent ticket remains in flight. Before extending the chain, the
replica checks that prefix at the outstanding ticket's width using the
fresh-turn thresholds. If all eligible members hit,
the replica lets the outstanding ticket finish and repeats the lookup at the
new anchor. The probe neither stages tokens nor updates evidence. For a single
sequence with a ready index, a persistent eligible hit therefore waits at most
one more fused completion (up to `K + 1` tokens) for a fresh turn. A changed
prefix, insufficient budget or a partial batch can still prevent a rewrite.

## Capacity and grouping

A nonzero width requires both speculative modes. The replica reserves enough KV space and verification rows for the largest possible advance. Under a token budget `T`, at most `floor(T / (K + 1))` members of width `K` fit in a verification batch. For example, `T = 256` and `K = 4` allow 51 members before applying member, bucket, and page limits. Ordinary decoding can use more members at the same token budget.

The [default batch policy](../../crates/keel-engine/src/sched.rs) prioritizes eligible pending verifications. It groups members by the original draft width of the highest-priority candidate. A change in batch size can change the next draft width, but it must never reinterpret an existing draft. The policy limits a new draft batch by the corresponding verification token budget.

If coalescing crosses into a physical bucket without the staged width,
the scheduler tests smaller physical buckets directly against the capture
index. It takes the largest matching bucket, or drains one proposal using
the negotiated execution fallback. Gaps in the promotion ladder require
work proportional to the number of buckets, independent of the gap size.

For a fresh draft, let `b_i = max(max_new_tokens_i - generated_i - 1, 0)`.
The policy filters members that cannot take even one proposal before
choosing a tier. It caps the width by the largest feasible per-member budget
and recomputes the tier after setting short tails aside. When every stream
has just one token left, the batch uses Decode.

An engine advertising [per-member budget truncation](../protocols/engine-extensions.md#speculative-budget-truncation)
can verify the entire mixed batch at this width. Without that guarantee, the
policy drafts only members with `b_i >= K` and gives the shorter members a
separate Decode turn after the pair. Only a submitted draft advances this
rotation. The host caps delivered tokens, scores and generation counters per
member. It keeps the actual engine cursor for fencing and publishes full pages
only through the common committed and validated prefix. A mismatched cut
cannot supply a live output frontier.

Context is a hard per-member limit. For every draft candidate the policy requires
`upper + K + 1 <= max_context_tokens`. A model with a fixed draft backbone can
also declare `ReplayAdapter::draft_block_rows()`. The replica passes this minimum
to `BatchPolicy::set_draft_block_rows`, including on policy replacement. When
the block does not fit, the default policy uses Decode. An adapter can need
extra positions for anchor and noise tokens even with a narrow head.

With lookahead enabled and `max_queue_depth >= 2`, the replica can submit a verification behind its draft before receiving the draft completion. This works because commands execute in order and the engine owns the proposed tokens. When host drafts are not required, the replica also reserves full `K + 1` verification page-table headroom before submitting `SpecDraft` so cross-page growth never interrupts or splits a draft/verify pair. A component that requires the draft on the host blocks this optimization. A component that negotiates worker-side lookup can consume the draft on device instead.

### Queuing Draft behind Verify

The CLI defaults `chain_max_members` to `128` for step-mode deployments when
`KEEL_SPEC_DEPTH2_DRAFT` is unset or `1`, and accepts `0`/`false`/`off` to
disable dependent drafts or an explicit non-negative integer ceiling.
An embedded application can select the upper bound per service or replica.
The default policy requires lookahead, at least two ticket slots and the
[dependent Draft capability](../protocols/engine-extensions.md#dependent-draft).
Host draft consumers keep the Verify barrier. For split Draft and Verify,
the replica handles CPU suffix proposals as follows.

- Once `write_host_proposal` materializes a host proposal into a submitted
  `SpecVerify`, the replica clears its pending flag immediately so mixed Verify
  waves continue chaining dependent `SpecDraft` on GPU behind that Verify.
- Under steady-state Depth-2 (`in_flight == 1` with a dependent `SpecDraft` in
  flight after the prior `SpecVerify` commits), the replica runs `n >= 6`
  suffix lookup right before submitting the paired `SpecVerify` and overrides
  matching members with explicit host tokens. Host grammar cursors keep
  their device drafts and prepared masks even in a self-loop. Device plans
  and unconstrained members remain eligible.
  Deferral rolls back new overrides for selection on retry. A proposal
  already staged by a submitted compacted Draft stays pending.
- If all eligible Verify members have a continuing suffix, the replica waits
  for their anchors so the next turn can skip neural Draft.

When a Verify or fused Decode is the sole outstanding ticket, the replica
checks the entire producer against the chain limit. Eligible members have a
matching slot and epoch, one outstanding verification, no host cursor and
no pending host proposal. Each dependent member consumes its own generation
and producer ticket. A host cursor in a self-loop may join an open split Draft.
Fenced slots retain ownership through retirement and discard late output.

A ready idle peer that passes component admission may wait through two
successful dependent launches before the replica reopens admission. A staged
proposal gets its Verify turn first. A host cursor outside a self-loop and a
short tail get a separate Decode turn after a submitted split. Paired Verify
preserves this debt. Rejected plans, control-only tickets and retries spend
no turns. An all-hit suffix rewrite of a fresh Draft counts as an open turn.

Within open rounds, priority orders candidates. After three bypasses the
default policy reserves a seat for a rotating ready slot. This cursor follows
a request across changes in tail eligibility and credits a compacted host
proposal on paired Verify. Dependent launches leave the cursor alone.
The bound on reopening admission excludes waits for pages, masks, component
readiness and execution capacity. See [engine metrics](../reference/metrics.md)
for probe and submission counters.

Only unconstrained Verify members contribute to the adaptive width survival
estimates. A constrained-only step preserves the last unconstrained estimate.
All committed tokens still contribute to throughput and latency accounting.

When the engine negotiates `vendor.keel.adaptive_verify_vw` and returns optional
counterfactual survival masses (`vendor.deepseek_v41.confidence_mass`) on
`StepDone.ext`, the scheduler decouples `K_draft` (kept at the tier ceiling for
a physical Verify bucket of at least 32) from the authoritative `target_vw`
carried in `StepBatch.verify_width` (wire fields `has_verify_width` and
`verify_width` in `keel_step_hdr`; `StepMember.flags` only carries `SAMPLE`,
`SCORES`, and `DEPENDENT_POS`), selects `target_vw ∈ {3, 4, K_draft + 1}` maximizing
`(1 + M(vw)/B) / T_model(B, vw, L)` with 3-step hysteresis, and excludes
adaptive-truncated draft positions (`>= selected_k`) from rejection counts.
The cycle and marginal cost models scale context length through 1,048,576
tokens and cap the context term there. A schedule of
`adaptive_spec_widths = [[96, 4], [384, 3], [512, 2]]` allows K=4 at both
64 and 96 members when the engine, token budget and context permit it.
`VerifyObservation::adaptive_vw_used` is the rounded mean of reported
`selected_k + 1` values, including the sample row for zero-proposal members.
It is zero when feedback is absent or inconsistent. The submitted target
only expresses the requested budget.

A censored position ages once per step. A member with zero tested proposals
contributes no rejection sample. A vector with a different member count falls
back to the scheduled widths, as does a width outside the accepted-to-drafted
range for its member. The step marker must match the v1 schema exactly. For
small batches, the fifth proposal follows the profitability rule below.
With one output token left, admission skips background suffix construction.
Each replica queues up to 32 [suffix index builds](#cpu-suffix-proposals)
and eight completed indices. When the build queue fills, the reactor can retry on another wave and
keep using neural or shared proposals. Retry cancels the prior epoch's build.
Installing a completed index preserves any staged proposal for the same build.

The ring uses the physical tenant bytes. The gateway reads the configured
tenant header (default `x-keel-tenant`). Without a nonempty header,
preprocessing derives the physical salt from the configured request fields
(default `cache_salt`). The router clears the physical tenant for the shared
namespace. An empty tenant disables both shared ring reads and writes.
The native request protocol encodes these bytes as hexadecimal `cache_scope`.
Billing identity is separate.

A sequence waiting for a constraint or with at most two tokens left before
the current Verify cannot launch a dependent Draft. The producer consumes
at least one token, leaving no room for a proposal and its anchor. Other
eligible members can still chain. The replica reserves pages and context
from the largest possible Verify advance. Without budget truncation every member must also have enough output
budget for full acceptance followed by the next round. After partial acceptance,
the next Verify starts at the returned cursor. A cancelled or terminal slot
drains the dependent Draft before release and discards its proposals.

This optimization needs an engine that can expose a pending Verify to the
host. If Draft and Verify completions arrive together, the replica can already
plan from the actual cursor. The Python coordinator makes one nonblocking
read for a racing speculative successor when the batch has space. It only
spins while idle after arming the command notification.

### Fast-tier single-step fused speculation (`vendor.keel.fused_spec_fast`)

When the engine negotiates the zero-payload Step marker
`vendor.keel.fused_spec_fast` (with `ExecMode::Decode`, `device_cursor_resolution`,
and `max_chain_depth > 0`), the default policy fuses `SpecDraft` and `SpecVerify`
into a single `ExecMode::Decode` step with `spec_width = K` and `max_output = K + 1`
for small batches (`B = 1..=8`) whenever all eligible members have no pending
draft and no host-cursor constraint. This halves IPC round-trips and SWMR
broadcasts, eliminates the separate Draft D2H readback and inter-graph launch
gap, and expands the Depth-2 overlap window (`FusedSpec(t) -> FusedSpec(t+1)`)
to cover the entire Draft + Verify cycle:

- The DeepSeek-V4.1 Engram component leaves both staging and lookback records
  absent when any member of a negotiated fused Decode has positive width.
  The worker owns the lookup. Zero-width Decode keeps its configured path.
- While `FusedSpec(t)` is in flight, the replica chains `FusedSpec(t+1)` with
  `DEPENDENT_POS` and `ChainResultKind::LastSampled` using the same arrival and
  suffix guards as `SpecVerify -> SpecDraft`. When `SpecVerify(t)` or `FusedSpec(t)` completes while
  `FusedSpec(t+1)` remains in flight, `seq.upper` tightens to
  `seq.committed + remaining_in_flight_rows` so long chains accumulate zero
  phantom KV reservations.
- Completions record `VerifyObservation` (including optional GPU `confidence_mass`
  and `S_5` telemetry for fifth-proposal gating) and draft/accepted counters
  identically to split `SpecDraft + SpecVerify`.
- A full set of [host proposals](#cpu-suffix-proposals) replaces a fresh fused
  turn with `SpecVerify`. A partial hit leaves the fused turn intact.
  [Adaptive selection](#adaptive-suffix-selection) also probes committed
  anchors during dependent fused chains.
- Batches larger than 8 members, host-cursor constrained members, and engines not
  advertising `vendor.keel.fused_spec_fast` continue to use split `SpecDraft` +
  `SpecVerify`.

### Coalescing

To prevent staggered arrival waves from fragmenting into disjoint sub-batches under `max_queue_depth > 1`, the replica and default policy enforce two complementary coalescing mechanisms:
- **In-flight coalescing barrier:** while a `Decode`, `SpecDraft`, `SpecVerify`, or `Mixed` step is already in flight, newly arrived idle `Running` sequences wait for the active decode wave to complete rather than launching a second disjoint `SpecDraft` or `Decode` batch, while paired `SpecDraft` → `SpecVerify` pipelining of the already-drafted batch continues uninterrupted.
- **Bounded idle handoff micro-coalesce window:** when the replica has no outstanding ticket and 1–15 Decode members are ready while additional handoffs are already loading locally or have finished Prefill and committed (`HandoffCommit` received within the `50 ms` imminence window while awaiting local prefix/stream finalization, or a fresh out-of-order commit within `50 ms`), the replica holds launch for a non-sliding window (default `500 µs` per wait, configurable via `Replica::set_decode_coalesce_window`) until those imminent handoffs land or the deadline expires. Pre-reserved `PrepareDecode` entries still executing on Prefill—and stale commits older than `50 ms`—are excluded so they cannot trigger repeated stalls. For all 1–15 ready members, an expired window stays closed until the burst clears or the external pending count increases. The window is bypassed at 16 or more ready members, with no imminent handoff, when draining, under admission or page pressure, and for prompt saves. During a hold, fenced releases and terminal saves stay pending until they can share the next ticket. A pending component lookup can still trigger an independent flush to free resources.

## Choosing a width

Choose a fixed width or an adaptive schedule. With no schedule and a fixed width of zero, the policy uses regular decode.

- `--spec-width 4` requests four proposals per member.
- `--adaptive-spec-widths 64:4,256:3,512:2` selects the first inclusive bound that covers the candidate batch. This example returns to regular decode above 512 candidates.

The [shared schedule validator](../../crates/keel-scheduling/src/speculative.rs) requires positive, strictly increasing batch bounds and rejects combining adaptive widths with a positive fixed width. The launcher checks the maximum width against the engine's `max_spec_tokens` and `max_batch_tokens`. If `max_spec_tokens` is missing, the model adapter uses a small default limit. A reported zero disables speculative width.

For an adaptive width, the host also limits proposals to `floor(T / B) - 1`
with a floor of zero, where `B` includes masked Verify padding.
Tier bounds still use logical candidate counts. With no padding,
`[[256, 4]]` and `T = 1024` yield width four through batch 204, width three
from 205 through 256, and regular Decode above 256. A fixed width instead
limits the number of members. The planner can enumerate the logical
ranges with `SpecSchedule::intervals`.

With `DefaultPolicy::dynamic_spec_width` enabled (the default), the policy
further adjusts the active draft width inside `[2, max_k]` from live
`SpecVerify` feedback delivered through `BatchPolicy::on_verify_bucket`. It
tracks per-position survival EMAs (`pos_survival_ema: [f32; 5]`, weight
`0.125`), verify cycle time EMA, and batch context lengths. Adding position `k`
must provide a marginal token gain `S_{k-1} / (1 + sum_{j<k-1} S_j)` at least
equal to the batch- and context-calibrated marginal cycle cost ratio; otherwise
the controller downshifts (`4 -> 3 -> 2`) after 3 consecutive agreeing
observations (3-step hysteresis) to prevent oscillation.

The replica projects TP-common captured shapes by `member_count`. Ordinary
Decode, fused Decode, Draft and Verify have separate member ladders. The
physical Verify bucket drives the cycle estimate and the adaptive threshold,
so 31 members padded to 32 can use a target width. A capture is evidence for
a shape. Sampling and context variants can still require fallback.

For indexed captures the dynamic policy chooses a width shared by Draft
and Verify in their respective buckets. It tries the preferred width,
the next wider capture within the ceiling, then the largest smaller one.
This also applies before the first observation and with adaptive Verify.
Fused execution requires a captured fused width and a final batch free of
host cursors. The remaining output and context budgets cap the width even
if only a wider shape was captured. Such tails can use ordinary Decode.

Automatic expansion from four proposals requires `max_spec_tokens >= 5`
and space for five Draft rows and six Verify rows per padded member. For
masked padding, expansion is bounded by the engine-declared
`promotion_max_members` (`12` by default for the DeepSeek V4.1 adapter,
with precapture override `KEEL_DEEPSEEK_V41_FAST_K5_MAX_BUCKET`). When
the engine supplies `captured_shapes`, the host intersects
`promotion_max_members` with the longest contiguous prefix of captured
Draft and Verify member buckets that cover the promoted width so every
smaller drain bucket also accepts it. An omitted `captured_shapes`
receipt keeps the engine-declared `promotion_max_members`; an explicitly
empty intersection sets it to zero and disables expansion. A staged
proposal keeps its original width through drain.

Verify buckets up to four qualify immediately. Higher buckets require
three agreeing observations of fifth-position survival above the expected
emissions at four proposals times the marginal cycle cost ratio. The cost
uses a short-context calibration term at eight members and scales the Verify
term by bucket and context. If confidence feedback is absent, measured
survival and the censored-tail forecast supply the estimate.

Before scheduling a dependent Draft, the replica reserves page space for the successor's maximum possible
width. The heartbeat reports the completed Verify width and clears it after
ordinary Decode. Engine replacement resets the acceptance controller.
When a narrower Verify cannot observe later positions, their estimates
approach the forecast gradually. The first probe of a new position uses
the prefix forecast as a prior. For later probes, old measurements lose
weight while the position is absent. Forecasts do not overwrite those
measurements.
With `dynamic_spec_width = false`, the configured schedule and physical
row limits still apply. Acceptance feedback cannot change the width.

When CUDA graphs are enabled, a launcher can supply the distinct positive widths reachable for `1..=max_seqs` unless an explicit nonempty value is already set. A bucket shape alone cannot prove that the engine captured its variant for a particular width.

Compare workloads at the same input lengths, sampling settings, and offered load. Track accepted proposals, delivered tokens per second, and time between delivered tokens. A longer proposal consumes more verification rows even if the first proposed token fails.
