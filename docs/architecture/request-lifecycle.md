# Life of a generation request

Consider a streaming chat request with an image and a prompt prefix that
another request has already computed. Assume separate prefill and decode
replicas. This path exercises two caches, a placement decision, and a handoff.

```mermaid
sequenceDiagram
    participant G as Gateway
    participant W as Preprocessing worker
    participant R as Router
    participant P as Prefill node
    participant D as Decode node
    G->>W: Prepare request
    W-->>G: Tokens, page keys, media references
    G->>R: Submit job and return address
    R->>P: Prepare vision when required
    P->>W: Request pixels on a cache miss
    W-->>P: Decoded pixels
    R->>P: Admit prefill with a lease
    P-->>R: Report progress
    R->>D: Reserve compatible decode capacity
    P-->>R: Report prefill completion
    P->>D: Transfer authorized pages and state
    D-->>R: Confirm load
    D-->>G: Stream encoded response frames
    D-->>R: Complete the lease
```

This is one possible ordering. The nodes can overlap ready work, and the
router can defer decoder selection until after prefill.

## Prepare the input

The gateway resolves the model and tier, obtains a request ID, and selects
a preprocessing worker. The worker [normalizes the request](../concepts/request-normalization.md),
plans the image, [renders the prompt](../concepts/rendering.md), and
[tokenizes](../concepts/tokenization.md) the result. A tokenization cache hit
saves CPU work. The worker computes chained page keys for a separate lookup
of model state. The queued job carries references to compressed images.

## Acquire resources

The router checks eligibility and queue limits. A queued prefix can be pinned
briefly. The router rechecks its availability when acquiring the execution
lease. On an image miss, the selected node arranges pixel decoding and
[vision processing](../concepts/multimodal-processing.md). A placement
reservation can precede the allocation of prompt pages.

The replica restores reusable state, waits for required loads, and submits
ready chunks. A [prefix hit](../concepts/prefix-caching.md) can still require
replaying part of the prompt. The worker reports progress as it approaches
the first sampled token.

## Transfer generation

The router chooses a decoder with a compatible tier, cache layout, and
capacity. The [handoff](disaggregated-serving.md) accounts for the first
sampled token, the prompt tail, and private state. The source must remain
available until the destination or a staging copy has finished reading it.
A hybrid replica that continues locally retains its original lease.

## Finish or cancel

The node [parses tokens](../concepts/streaming.md) and encodes the response
for the original API. Frames return to the waiting gateway directly. The
gateway writes them to the client and records [delivery timing](../reference/metrics.md).
A disconnected client cancels outstanding work. Resource owners still wait
for outstanding execution and transfer acknowledgments before reusing slots.
See [failure handling](fault-tolerance.md) for cases where an acknowledgment
cannot arrive.

## Planned transfer of request ownership

The [work image](../../crates/keel-router/src/router/migrate_work.rs)
captures requests at a router owner boundary for the
[master migration protocol](../protocols/master-migration.md). Its versioned
postcard payload keeps the original gateway return route, prompt and usage
keys, opaque adapter inputs, both sides of a handoff, outstanding I/O proofs
and each physical allocation. A queued retry and a retiring allocation may
share a request ID. The old allocation keeps its own lease until its matching
receipt arrives.

The receiving router installs the image passively. It restores FIFO stamps
including tombstones, partial sweeps and wait budgets, rebuilds deadline and
pin indexes, and checks per-replica charges against allocation owners before
replacing the previous image. Monotonic times use a common reference at S.
The target supplies the corresponding local reference including elapsed
migration time. Diagnostic timing histograms and pressure log suppression
stay local. The auxiliary usage-key memory counter follows the restored
buffers' actual capacities.

The host must restore the matching page, topology, policy and outbound
state and check the final cut before granting authority. A lead waiting for
an earlier mailbox prefix blocks the cut. A resource policy must explicitly
support exporting and restoring its private history. The default
`ResourcePolicy` implementation rejects migration. The work codec runs no
policy callbacks, sends no commands and grants no authority by itself.
