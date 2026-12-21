# Tokenization

Keel can reuse token IDs for a block of text anywhere in a prompt. For
example, a tool declaration shared by several requests can hit the token
cache even when the requests have different system prefixes. Model KV reuse
has a separate prefix and cache-domain requirement.

## Safe segmentation

The [tokenizer profile](../../crates/keel-tokenize/src/profile.rs) inspects
`tokenizer.json` for operations that would change results across a split.
Examples include byte-pair encoding (BPE) dropout and added tokens that consume
surrounding whitespace. An ineligible profile gets a single volatile chunk.
The scanner still isolates [literal ranges and image slots](rendering.md).

A chunk policy covers the entire UTF-8 prompt with consecutive byte ranges.
A cut gives the class of the range that follows it. The scanner merges ranges
at unsafe boundaries, retaining the more restrictive class. Some byte-level
profiles also allow splits inside plain text at known pre-token boundaries.

Use `Tokenizer::from_json_with_splits` to supply certified regex sequences
from the adapter. The sequence must reset after a run of numerals and after
a line break followed by a non-space, independently of surrounding text.
Keel compares the complete ordered sequence and verifies isolated splits,
a regex-free ByteLevel stage and the normal token safety checks at load time.
Unmatched pipelines and `Tokenizer::from_json` use structural boundaries only.
[Model presets](../../crates/keel-models/src/custom/mod.rs) include the
three-stage digit, CJK and text split. Check new presets by comparing
partitioned encoding to full encoding with the same added tokens.

| Class | Typical prompt content | Reuse |
| --- | --- | --- |
| `Shared` | Opening markup, leading system text and tool definitions | Eligible |
| `Session` | Conversation history | Eligible |
| `Volatile` | Current generation header or evolving tail | Encode for this request |

The default tokenization policy uses
a 1 KiB minimum for caching. It groups short adjacent ranges of the same
cacheable class. Closed ranges over 256 KiB split near 64 KiB targets where
safe. An open final cacheable range seals stable session chunks near 64 KiB
and leaves the tail volatile. Appending text can then reuse the sealed keys.

## Encoding and assembly

The [pipeline](../../crates/keel-tokenize/src/pipeline.rs) separates cache
identity from CPU scheduling.

1. `plan` scans the prompt, chooses chunks and probes the optional store.
   Each lookup can hit locally, miss, or wait for a remote read.
2. `encode_unit` handles independent work, typically around 8 KiB per unit
   where safe boundaries exist. Small jobs can finish during planning. A
   shared `Inflight` registry lets overlapping requests claim the same work
   once. A failed claim releases waiters to try again.
3. `assemble` resolves outstanding lookups, encodes fallbacks and joins
   results in prompt order. It inserts the current request's image tokens
   and returns token IDs, expanded media spans, chunk spans and statistics.

The [chunk key](../../crates/keel-tokenize/src/chunk.rs) is a 128-bit BLAKE3
digest over a tokenizer fingerprint, the text and its length, relative literal
ranges and relative media positions and lengths. The fingerprint covers the
implementation version, tokenizer library version and complete tokenizer JSON.
A cached entry contains non-image IDs and insertion indices. The same entry
can expand to different token counts when the image changes. The key omits
tenant, billing salt, chunk class and image digest.

## Shared chunk cache

[`SharedChunkStore`](../../crates/keel-tokenize/src/shared.rs) keeps a local
arena and a mirror of the [router directory](../../crates/keel-router/src/chunk_service.rs).
A single advertised holder per key can coexist with local copies. Workers
synchronize snapshots and revision deltas in the background. A gap beyond
retained history requires a new snapshot. Local hits remain available.

Remote lookup reads the advertised holder directly through guarded transport.
The holder checks the arena and slot generation before granting the read.
A missing peer, exhausted budget or timeout falls back to local encoding.
Only evidence of a stale location justifies invalidating that version.
A deadline ends the caller's wait. Staging memory and transfer credit remain
charged until the outstanding read actually completes.

Managed gateway defaults allocate 256 MiB for the arena and allow 50 ms for a
remote lookup. A zero arena size disables the cache. The arena budget excludes
directory and staging memory. Spill transfers are opportunistic. A planned
drain instead reserves the target version until the router acknowledges a
conditional ownership transfer. For stale or slow reads, inspect
`GET /admin/v1/chunk-cache` for revision lag, transport errors and timeouts.
See the [shared cache tests](../../crates/keel-tokenize/tests/shared_cache.rs).

## Incremental decoding

The [ByteLevel detokenizer](../../crates/keel-tokenize/src/detokenize.rs)
shares a byte table across requests. It emits complete UTF-8 prefixes and can
hold up to three partial bytes. Invalid sequences use replacement characters.
The [stream parser](streaming.md) receives the original token ID with decoded
text so it can distinguish a control token from an ordinary spelling.
