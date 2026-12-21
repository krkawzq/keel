# Engine extensions

## Record framing

Use a single aligned record format for negotiated fields of generation,
restore, operation, step, member, result and auxiliary payloads.

```text
schema_id:u16  flags:u16  payload_bytes:u32  payload  zero_pad_to_8
```

`Select` assigns dense nonzero IDs to exact
`(namespace, name, schema_digest, scope, direction)` tuples. Each entry
declares cardinality, byte limit and required semantics. Reserve `std` for
shared codecs and `vendor.<owner>` for model or backend codecs. Resolve
names once. Session IDs for schemas must never appear in durable data or
Link messages. Carry stable schema identities there and re-encode locally.
Use the same registry for named cold control operations with declared
mutability, FD arity and typed JSON payloads. See
[elastic controls](../../crates/keel-engine-protocol/ELASTIC.md) for
`std.profile_activation`, slot cuts and their reply formats. The
[segmented KV contract](../../crates/keel-engine-protocol/ELASTIC.md#segmented-kv-bindings)
defines `std.kv_extent_unmap` and `std.kv_extent_map`. Only the map call
carries an extension FD. Neither call changes the core schema.

Bit 0 means required. Other bits are zero. Unknown optional records may be
skipped after framing validation. Reject unknown required records, wrong
scope, duplicates of singletons and conflicting required flags. Semantics
affecting output, write protection or restoration must be required. Enforce
disjoint, exhaustive ranges for step and member extensions. An invalid
outer frame loses the session. An isolatable bad member fails that member
before mutation. A malformed common container fails the entire submission.
No magic scanning, nested copies of the envelope or unregistered raw opcodes.

## Generation

| Record | Contract |
| --- | --- |
| `std.penalties`, `std.min_p`, `std.token_filter` | Repetition, presence and frequency values with explicit history scope, minimum probability threshold, banned IDs and sparse biases. Reject unsupported ordering or policy combinations. |
| `std.constraint` | Primary format, activation rule, optional trigger and fallback, and a compilation cache digest. |
| `std.control_gate` | A finite state machine that masks selected control token IDs during generation. |
| `std.scores` | Requested top count and score semantics. Require one sampled log probability and a bounded list of ID/score pairs per emitted token, including the first P token. |

The [standard codecs](../../crates/keel-engine-protocol/src/ext.rs) define payloads. Scores travel with each emitted token. Use `std.gen_state` only for a consistent restore record. A `std.write_receipt` reports actual bytes written to a span. The `std.artifact_span` record is a count and four reserved bytes followed by 32-byte entries with artifact ID, token offset, token count, row offset and row count. Offsets are relative to the current chunk and the complete embedding respectively.

### Constraint

`std.constraint` is a generation singleton with a 524,288-byte limit
including its header and trigger IDs.
The [C header](../../crates/keel-engine-protocol/include/keel_engine_ipc.h)
defines `keel_std_constraint_hdr_t`. Its 32 bytes use little-endian integers.

| Offset | Field | Meaning |
| ---: | --- | --- |
| 0 | `format: u8` | 1 JSON object, 2 JSON schema, 3 regex, 4 grammar, 5 structural tag, 6 model-defined tool plan |
| 1 | `activation: u8` | 0 Immediate, 1 AfterReasoning, 2 Triggered |
| 2 | `fallback_format: u8` | 0 absent, otherwise a supported standard format (1–5) |
| 3 | `trigger_count: u8` | 1–16 for Triggered, zero otherwise |
| 4 | `bound_token_id: u32` | `0xffffffff` absent. A supplied ID requires Triggered activation. |
| 8 | `payload_len: u32` | Primary payload byte count; for format 6 this includes the 40-byte custom prefix |
| 12 | `fallback_len: u32` | Fallback UTF-8 byte count |
| 16 | `digest: [u8; 16]` | First 16 bytes of SHA-256 over canonical compilation inputs. All zeros mean unset. |

Append `trigger_count` global token IDs as little-endian u32 values,
then the primary payload (the 40-byte custom prefix followed by UTF-8 for
format 6, or UTF-8 directly for formats 1–5) and the fallback UTF-8 bytes
without separators. The exact record payload size is
`32 + 4 * trigger_count + payload_len + fallback_len`. JSON object has an
empty payload. Every other present format needs a nonempty UTF-8 payload.
An absent fallback has zero length. Validate IDs against the vocabulary
and both formats against negotiated capabilities.

For format 6, the primary payload starts with a 40-byte little-endian
`keel_custom_constraint_t`: `format_id: u32` at offset 0, `max_bytes: u32`
at offset 4, and `schema_digest: [u8; 32]` at offset 8. The UTF-8 payload
follows the prefix, so `payload_len` equals `40 + utf8_byte_count`.
`max_bytes` bounds only the trailing UTF-8 byte count. `format_id` must be
nonzero, `schema_digest` must not be all zero, `max_bytes <= 524288`, and
the trailing UTF-8 length must not exceed `max_bytes`. Format 6 negotiates
the capability `custom:{format_id}:{schema_digest_hex}:{max_bytes}` (with
`schema_digest_hex` as 64 lowercase hex digits).

Immediate constrains the first sample. AfterReasoning waits for reasoning
to close. Triggered matches the ordered token sequence and constrains the
next sample after the final trigger ID. If the bound ID occurs first, force
the remaining trigger sequence. Preserve trigger progress and binding
through replay. The compilation digest is independent of the negotiated
record schema digest. With an unset key the engine can key compilation by
format and payload. Invalid wire data fails validation. Format 6 requires
a matching negotiated capability. It uses Immediate for a prefilled opener
or Triggered for an explicit token sequence. It cannot serve as a fallback
format, though a format 6 primary constraint may carry a standard fallback
(formats 1–5). The model adapter owns the JSON payload semantics.

### Control gate

`std.control_gate` is a generation singleton with a 512-byte limit.
`keel_std_control_gate_hdr_t` contains four u8 fields in order,
`initial_state`, `state_count` (1–16), `token_count` (1–8) and
`transition_count` (0–64), followed by a zero u32. After this 8-byte header
append the following arrays in order.

1. `token_count` distinct global token IDs as little-endian u32 values
   below the vocabulary size.
2. One u8 ban mask per state. Set bit `i` to ban token ID `token_ids[i]`.
   Unused upper bits must be zero. The filtered sampler takes up to four
   dynamic bans per row. For the committed state the runtime adds any
   remaining bans to the sparse deny list.
3. `(4 - state_count % 4) % 4` zero bytes for alignment.
4. `transition_count` four-byte `keel_std_control_gate_edge_t` entries.
   Each holds `from_state`, `token_idx`, `to_state` and a zero reserved
   byte, all u8.

The exact payload size is `8 + 4 * token_count + state_count + pad_bytes +
4 * transition_count`. The initial state and both ends of each edge must
be below `state_count`, and `token_idx` must be below `token_count`.
Each source state and token index pair may appear only once. Apply the
current mask before sampling. Advance on accepted tokens and keep the
state unchanged for a missing edge. Restore the same state on replay.
These records use protocol version 1 and require matching negotiated layouts.

## Prefill capabilities

These required node-to-engine Step singleton descriptors have zero payload
capacity. They add no records or changes to the core wire layout. The
digest is SHA-256 of the full feature name followed by `:step:v1`.

* `vendor.keel.prefill_depth2` advertises asynchronous prompt overlap.
  The session requires capacity for at least two unretired Step tickets.
* `vendor.keel.constraint_early_prefill` permits slot acquisition and
  non-sampling prompt work during [asynchronous compilation](#asynchronous-constraints).
  The engine must retain the complete generation spec and defer matcher
  creation, replay and mask access until compilation succeeds. This applies
  to each member, including in mixed steps. A release before compilation
  completes must work without a matcher.
* `vendor.keel.prefill_late_tail_N` sets `Capabilities.extensions.late_tail`
  to the positive decimal u32 value N. A Step plan accepts at most one
  such marker. An adapter chooses its default tail width together with its
  restore extensions and advertises the matching
  `vendor.keel.prefill_late_tail_N` marker. Keep the node and engine in the
  same numerical compatibility domain.

## Host Verify

`vendor.keel.host_verify` is a required node-to-engine Step singleton with
zero payload capacity and the SHA-256 digest of
`vendor.keel.host_verify:anchor-and-proposals:v1`. The descriptor is a
capability marker. It adds no binary step record. A supporting engine must
accept a Verify member with `InputSource::Tokens`, no chained predecessor
and exactly K + 1 explicit tokens. The first token is the pending sample
and the following K tokens are proposals. A batch may also include ordinary
chained Verify members. Validate the slice before touching slot state and
use the same target verification and completion rules for both sources.

A Step execution option can declare `max_host_verify_width` alongside
`speculation`. Select it only with this exact descriptor and split speculation.
The value counts proposals, excludes the anchor and must be at least
`speculation.split_draft_verify.max_width` and below 65535. Omitting it
uses the split limit. Without the descriptor, explicit Verify is unavailable.
Draft, fused Decode and chained Verify always use the neural limit.

The shape carries the largest proposal count. Without an explicit
`verify_width`, every member uses that count. When the batch includes a
host proposal, an explicit row count allows unequal proposal counts provided
every member can supply those rows. For example, a host K of 7 and a chained
K of 5 can share six Verify rows per member. An eight-row target requires
at least seven proposals from every member. The sum of all proposal counts
plus one anchor per member must fit in `shape.token_rows`, which must not
exceed `physical_row_budget`. The six-row target in this example still
requires 8 + 6 = 14 physical rows.

See [CPU suffix proposals](../concepts/speculative-decoding.md#cpu-suffix-proposals).

## Speculative budget truncation

`vendor.keel.spec_budget_truncation` is a capability marker for split Draft and
Verify. Select a required node-to-engine Step singleton with zero payload capacity
and the SHA-256 digest of `vendor.keel.spec_budget_truncation:step:v1`. The host
sends no marker record. Advertising it promises that both actions accept
provisional rows past a member's output budget while enforcing context, protected
prefix and writable page limits for all `K + 1` rows. Verify must stop at the
first terminal condition and return tokens, scores, accepted count, committed
position and resumable state for that cut. See [batch selection](../concepts/speculative-decoding.md#capacity-and-grouping)
for the fallback used by engines that validate the entire width against the budget.

## Dependent Draft

`vendor.keel.spec_depth2_draft` is a required node-to-engine Step singleton
with zero payload capacity, no control mutation or file descriptors, and
the SHA-256 digest of `vendor.keel.spec_depth2_draft:step:v1`. It adds no
wire fields or records. The selected execution policy must support split
speculation, device cursor resolution, a nonzero chain depth and at least
two outstanding tickets.

Advertising the marker promises that Draft can consume an unresolved
Verify for the same slot generation. The member carries `DEPENDENT_POS`,
the Verify ticket and `LastSampled` with no inline tokens. Resolve both
the cursor and pending sample from the producer. The supplied position is
a reservation upper bound. Draft leaves the committed cursor unchanged.
Return a skipped member without proposals or state mutation if the producer
fails or finishes. Retire tickets in order even when individual members
are skipped. The node discards a skipped successor after fencing its producer.
An unexpected skip on a live slot or a dependent Draft reporting a different
committed cursor fails that slot with `INVALID_STATE`. Engines lacking this
support must omit the marker.
See [queuing Draft behind Verify](../concepts/speculative-decoding.md#queuing-draft-behind-verify)
for host scheduling and opt-in.

## Asynchronous constraints

Engines with `limits.max_aux_tasks > 0` may advertise two required
node-to-engine `Aux` singletons to keep constraint compilation and host-cursor
mask preparation off the `StepSubmit` critical path without modifying core wire
framing. The [core schema](../../crates/keel-engine-protocol/schema/core_v1.json)
defines the negotiated digests.

| Descriptor | Max bytes | Metadata layout |
| --- | ---: | --- |
| `std.constraint_compile` | 524,360 | `<II:replay_count,locator_bytes>` with `replay_count <= 16`, then that many little-endian `u32` tokens, the locator, and the exact `std.constraint` wire payload. |
| `std.constraint_prepare` | 16 | `<IIQ:slot,slot_gen,committed_pos>` (16 bytes). |

A zero-length locator selects ordinary engine compilation. A nonempty
locator requires `compiled_v1` in `generation.supports_constraints` and
the negotiated `std.constraint_compile` `Aux` descriptor (with
`limits.max_aux_tasks > 0` and `aux.max_concurrency > 0`). It contains `KCP1`, the raw 32-byte SHA-256 of the program and
a 1–107 byte ASCII abstract socket name without its leading NUL. The client
sends the raw digest and receives a little-endian 32-bit length followed by
that many bytes. Zero means unavailable. Check the length against 128 MiB
and verify the digest before decoding. Installation failure terminates this
admission. Retry with the same program identity on activation.

The portable job representation adds the five-byte prefix `0xff K C P 1`,
a little-endian 16-bit reference length, 1–16,384 reference bytes and the
ordinary unmodified generation options. It reserves room for all 16 replay
tokens and the largest locator. Only the destination broker resolves the
reference. See [pool ownership](../components/constraints.md#compile-on-a-preprocessing-worker).

* **Cold compilation and P→D pre-compile (`std.constraint_compile`)**:
  When a Decode replica receives a P→D handoff reservation (`prepare_decode`)
  carrying `std.constraint`, it can start `std.constraint_compile`
  with `replay_tokens = []` so schema compilation overlaps with Prefill on P.
  The replica tracks at most `limits.max_active_requests` unactivated warmups.
  Excess reservations compile normally at activation.
  If the reservation is cancelled or fails before activation, the replica
  detaches the orphaned waiters immediately. The cancelled ticket stays fenced
  until completion and cannot settle a new request for the same schema.
  Queued work and unconsumed reservations hold the quiescence barrier.
  Closing admission cancels unactivated reservations and keeps active waiters.
  On a supervised replica, expiry of the auxiliary deadline for an inline
  compile emits `engine.constraint_compile_timeout` and queues
  `AuxCancel(DeadlineExceeded)`. Active waiters fail and drain their
  writes. A reservation that has yet to activate can submit a fresh compile
  at activation. The cancelled ticket retains its credit until `AuxDone`.
  Cancellation starts one bounded auxiliary interval for retirement.
  Missing that deadline triggers the [progress watchdog](../components/engine.md#failure-and-replacement).
  Under contention, a burst reserves one credit for compilation. Single
  credits alternate between mask preparation and compilation. When
  compilation already occupies its full share, masks keep the remaining
  credit even if more compiles are queued.
  Activation checks the original reservation's constraint bytes for both
  pending and completed warmups. A mismatch fails the request.
  At activation, an in-flight pre-compile keeps the same ticket. A completed
  successful warmup requires a fresh asynchronous admission check because
  the receipt conveys no lease lifetime. Device plans share this check across
  handoff tokens. Host cursors include the handoff token in the check, or
  replay it if the engine changes from a device plan to a host cursor.
  A failed revalidation ends the request without an automatic retry.
  Non-handoff admissions follow the same path in `Phase::Loading`, coalescing
  identical `(constraint, replay_tokens)` payloads while active Decode and
  speculative peers continue running uninterrupted. On `AuxItemStatus::Ok`,
  `AuxItemResult.flags` encodes bitflags: bit `0` (`1`) indicates a
  host-cursor program (`0` = device-resident finite plan), and bit `1` (`2`)
  indicates `FLAG_IN_SELF_LOOP` (active host-cursor state inside an O(1)
  `OP_STRING` / `OP_RAW` self-loop). A compile receipt setting bit 1
  without bit 0 fails the request. A prepare receipt refers to an existing
  host cursor and reports bit 1 alone.
* **Early prompt work** requires the exact
  [Step marker](#prefill-capabilities), chunk support and ready KV.
  The replica admits a complete chunk budget strictly before the prompt
  end and outside the Late tail. It excludes media, boundary grants, resumed
  output and incoming handoffs. Every such member has zero output budget.
  A non-sampling completion may report an abort. A successful terminal
  reason on such a chunk is a step fault and cannot finalize the prompt.
  Single-chunk prompts, final sampling and engines without the marker wait
  for successful compilation. Completed pages stay private and handoff
  transfers wait for success. A failed compile or load timeout fences only
  the affected request. Its outstanding writes drain before release and
  no token is published.
* **Steady-state host-cursor mask preparation (`std.constraint_prepare`)**:
  After a host-cursor sequence commits a token in `StepDone`, the replica clears
  `constraint_in_self_loop`, marks the slot `constraint_pending`, and submits
  `std.constraint_prepare` so the engine computes the next anchor mask
  on a background thread without blocking `StepSubmit` batches. On
  `AuxItemStatus::Ok`, bit `1` (`2`) of `AuxItemResult.flags` reports
  `FLAG_IN_SELF_LOOP` for the prepared state. The scheduler skips
  `constraint_pending` slots across all TP ranks in lockstep until `AuxDone`
  clears the pending flag. In speculative mode, host-cursor slots whose
  `FLAG_IN_SELF_LOOP` bit is set join peer `SpecDraft`/`SpecVerify` waves at
  `K>0` (never chaining depth-2 `Draft` behind `Verify`), and revert to `K=0`
  dedicated `Decode` turns whenever `!constraint_in_self_loop`. Those turns
  include strict-budget tails. Equal-priority members rotate independently
  within the draft and deferred Decode sets, even at a one-member limit.
  See [queuing Draft behind Verify](../concepts/speculative-decoding.md#queuing-draft-behind-verify)
  for the service bound when a mask becomes ready during Verify.

The replica submits independent mask tickets in a burst up to the available
auxiliary credits. When both extensions are enabled and the limit exceeds
one, cold compiles alone can occupy at most the limit minus one. With a
single credit, contending compiles and masks alternate. A cancelled receipt
retires its ticket without updating a replacement slot. A live mask result
must match the pending request, slot generation, epoch and committed position.
