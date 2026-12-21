# Prefix caching

A request can reuse key-value (KV) entries for a contiguous prefix of full
token pages. There are three separate questions when interpreting a hit.

- How much of the prompt is registered in the cache?
- How far can the chosen replica resume without rebuilding model state?
- How many tokens should the response count as cached?

These values can differ even for two identical prompts.

## Page identity

A [cache domain](../../crates/keel-scheduling/src/prefix.rs) groups the
engine's prefix compatibility tag (`cache_compat`), token count per page and
ordered list of component names and coverage modes. A separate handoff
compatibility tag can be supplied in `extensions["handoff"]`; when absent,
handoff compatibility falls back to `cache_compat`. Direct handoff places
additional requirements on the model identity, vocabulary and component
geometry.

The preprocessor and the replica use the same [key encoding](../../crates/keel-pages/src/key.rs).
For an implementation that needs to reproduce keys, let `H` denote XXH3-128
and encode integers in little-endian order.

1. Hash the key version (`1`, u64), prefix tag (u128), page size in tokens
   (u32) and tenant bytes to obtain the seed.
2. For each full page, hash the previous key (the seed for page one) followed
   by the token IDs as u32 values. Omit a partial last page.
3. If the page intersects media, append a single byte `0x01` and the 16-byte
   media digest **before** hashing that page. The digest is `H` over the
   intersecting spans sorted by span, each encoded as absolute start and
   exclusive end (u32) followed by the 16-byte media ID. A text-only page
   has no suffix.

Changing an image changes the key at its first affected page and propagates
through the remaining chain. Matching placeholder tokens alone cannot
establish that the underlying media matches.

The router resolves the physical tenant namespace before forwarding a job.
For managed admission, the node passes the resulting full-page chain in
`Admission::prompt_keys`. The replica reuses it for the same cache domain and
exact full-page count. Missing or mismatched metadata triggers local derivation.
Callers supplying keys must bind them to the admitted tenant, tokens and media.

The active sequence retains this chain for prompt seals and checkpoints.
After validation, it extends the chain from its last full page through the
committed cut, including any mixed prompt/output page. A replayed suffix
contributes once. Terminal seals, frontier reservation and frontier completion
use the same keys. Frontier selection, reuse ranking and sliding-window rebuild
still use the original token cut and the saved state intervals. Logical billing
keys use their own namespace and block size.

## Workspace locality

Global page registration is prefix closed. A single region can lose a
middle copy while another region keeps the global chain alive. Each region
tracks one contiguous resident path, storing a 128-bit key per indexed page.
Removing a copy truncates that path at the removed key. Publication can
extend the path or switch branches when the predecessor is still present.

For a job with chained keys the router binary-searches each region path
and intersects the proven lengths across all EveryPage kinds. It checks
additional pages against the directory until the first incomplete page.
This takes logarithmic probes on the indexed path. Other branches and
fragmented residency can require a linear scan. The public
`workspace_prefixes` helper also checks the key slice for callers that
supply arbitrary keys. The public `prefix_local_contiguous` also verifies
parent links and stops at a missing or unrelated key. Internal scheduling
uses chained keys directly.

## From lookup to execution

The [directory](../components/pages.md) reports the deepest registered page
and the deepest page with all requested boundary snapshots. Every newly
computed page depends on the exact parent chain. If a second writer
recomputes an existing page, the directory keeps the first writer's
version. The losing lease can finish privately, but it cannot publish
the dependent suffix. Independently computed bytes can differ even with
the same input. Only a verified transfer can inherit a page incarnation.

For example, a 192-token shared header on 64-token pages has three full
pages. A continuation that gathers all three can publish its first new page
at index 3. A continuation that recomputes the header from zero can collide
at page 0 and lose its entire suffix. A two-token shared header has no full
page and creates no branch in the physical page tree.

The [router](../components/router.md#prefix-selection) preserves the usable
parent chain across small gathers. A hit requiring a load becomes usable
after all relevant copies complete. A hard placement limit, missing boundary,
unreachable source or local-only retry can still shorten the prefix.
[Publication diagnostics](../reference/metrics.md#per-request-publication-diagnostics)
report these cases separately from host snapshot selection.

The replica reserves at least the last prompt token for execution to obtain
the first output distribution. A compatible
[request checkpoint](../architecture/kv-cache.md#reusing-request-state)
can resume partway through the next page if the private tail is available.
The page hit counter only counts complete pages. The execution cursor
controls the remaining prefill charge. Billing keeps its own scope and
publication order. Without a snapshot, the model adapter can
request a longer replay window. The adapter's restore cursor is the smaller
of the matched token count and the prompt length minus the replay window,
floored at zero. When this backs up into cached pages, the replica applies
the adapter's alignment rule before replay. The `protected_prefix_end` field
retains the matched extent so replay can protect shared entries from writes.

For example, consider 64-token pages, a 257-token prompt, four matched
pages and a 128-token replay window with no boundary snapshot.

| Quantity | Tokens |
| --- | ---: |
| Matched extent | 256 |
| Latest start satisfying the replay window | 129 |
| Start after alignment | 128 |
| Prompt tokens to execute | 129 |

The partial tail contributes one token. The replica replays 128 tokens inside
the cached prefix. A replay that intersects image spans may still need
embeddings. Restoring a private state snapshot during prefill-to-decode
handoff follows a [separate path](../architecture/kv-cache.md).

## Physical isolation and logical accounting

The preprocessor derives [two independent identities](request-normalization.md#cache-identity).
Only the physical tenant affects the page key. A physical hit means a lease
selected a cached prefix at admission. Replay, transfer cost and actual
prefill rows are separate measurements.

The [router](../components/router.md#policy-interfaces) reports physical hits
when no usage policy is installed. A serving binary can install a
[billing policy](../../crates/keel-billing/src/lib.rs). Its only
request-visible effect is the reported cached-token count. Physical keys,
queue admission, placement, scheduling weights, allocated KV pages and
engine replay are independent of this report. The
[history component](../components/accounting.md) owns retention,
pending keys, snapshot I/O and an independent
[prefix index](../components/pages.md#scoped-prefix-index) keyed by
billing domain and partition. Hot and cold physical replicas share this history.
Physical eviction does not delete it. History expiry frees no physical slots.

The policy works with three inputs in tokens.

- `P` is the physical prefix used by the admitting lease.
- `B` is the longest prefix the model planner expects an eligible candidate
  to use at dispatch, including reachable remote pages allowed by the
  planning budget. Admission may subsequently shorten the prefix.
- `H` is the longest contiguous fresh prefix for this partition before the
  request registers its prompt.

| Configured basis | Cached tokens |
| --- | --- |
| `physical` | P |
| `history` | H |
| `physical_and_history` | min(P, H) |
| `best_and_history` | min(H, max(P, B)) |

All results are capped at the prompt length. A known miss has H = 0.
The default for a missing identity is P. An invalid selected identity
gets no discount and records no history. Neither condition prevents
generation. For example, a new user can reuse
128 physical tokens and see zero cached tokens. If a returning user has
128 tokens of history and a busy replica could reuse all 128, the planner
may send the request to a cold replica. With `best_and_history` the response
still reports 128 cached tokens. If every candidate is cold, only `history`
can give that discount.

### Request lifetime

The gateway forwards separate physical and logical key hints from the router.
The preprocessing worker builds the model's logical chain alongside the
physical keys. The router checks the expected seed and block count and
recomputes missing or stale chains. The queue allows additional memory
for these optional keys up to one eighth of its configured byte limit.
Exceeding that allowance discards the optimization without affecting a
request's admission charge. The first admission moves the keys to private
state and strips them and the billing identity from replica commands. Identical in-flight chains in the same billing
domain share a buffer while retaining independent partition credit.

The router reads history immediately before dispatch. The first successful
Link send registers the prompt. An unsuccessful send or cancellation before
that point grants no history. A later cancellation retains the committed
prompt. Transparent retries recompute the reported hit with the new physical
facts and the original observation. See [dispatch semantics](../components/router.md#cache-usage-and-dispatch)
and [pressure behavior](../reference/configuration.md#per-domain-settings).

On successful generation the node can return additional complete chained keys.
The last sampled token is excluded because the model has not consumed it.
A partial prompt tail can join the first output tokens to complete a page.
A nonempty continuation refreshes the completed path at finish time if its
prompt is still present. Aborted outputs do not extend history.

One router owns the history. With no input snapshot it starts empty.
The model derives its logical chain from the model ID, effective tenant,
logical block size, tokens and media digests. The engine compatibility tag,
physical page size and pool layout can change across a
[maintenance restart](../operations/administration.md#restart-with-prefix-history).
Keep the tokenization and media identity semantics stable for a given model ID.
See [policy configuration](../reference/configuration.md#cache-accounting)
for identity precedence, limits and retention.
