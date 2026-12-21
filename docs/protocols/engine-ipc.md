# Engine IPC

The [core schema](../../crates/keel-engine-protocol/schema/core_v1.json) defines protocol version 1. Match its SHA-256 digest in Hello before sending descriptors. The [generated C header](../../crates/keel-engine-protocol/include/keel_engine_ipc.h) gives every offset. Consult the [codec](../../crates/keel-engine-protocol/src/ipc/codec.rs) for variable arrays and padding. Integers and floats use little-endian order.

## Session setup

The Rust coordinator rejects negative or closed inherited descriptors.
Rust endpoints reject timeouts that exceed the monotonic clock range.

A spawned coordinator inherits the Unix stream in `KEEL_ENGINE_FD`. A listener can accept an independent local connection. The node initiates all RPCs. JSON uses snake-case `method` and `status` discriminators. Apply the [plan and memory rules](capability-negotiation.md) before advertising a replica.

| Method | Successful reply | Effect |
| --- | --- | --- |
| hello | offer | Verify session nonce, version, build and schema digest. |
| select | selected | Freeze the plan, effective limits and extension table. |
| attach_ring | ring_attached | Send one memfd followed by command and event eventfds. |
| attach_buffer | buffer_attached | Send one sealed-size memfd with purpose, access and generation. |
| bind_region | region_bound | Node supplies one rank view and its backing descriptor. |
| export_region | region_exported | Engine returns the selected view and its backing descriptor. |
| prepare | prepared | Check binding digest, purpose, rank receipts, shapes and memory use. |
| activate | ready | Confirm the selected plan and typed registration. |
| health | health_ok | Read readiness and detail independently of ticket progress. |
| ext_call | ext_reply | Resolve an exact [control schema](engine-extensions.md) and enforce FD arity. |
| detach_buffer | buffer_detached | Remove an idle buffer generation. |
| unbind_region | region_unbound | Retire an idle mapping generation. |
| shutdown | shutdown_ack | Complete the requested drain and stop the coordinator. |

An `error` carries a structured failure with domain, code, scope, retryability, mutation status and bounded detail.

### State participants and preparation

For a managed workspace or an exported lease, `memory.ranks` inventories
every execution rank in `0..world_size` exactly once, in any order. Each
`kv_kinds[i].ranks` lists the nonempty subset that stores this kind. A
pipeline stage can own only its local layers, and a compute-only rank can
be absent from every kind. The rank field is the global execution ordinal
within the selected engine session. Each entry must match its inventory
device UUID. A sharding group names actual participant IDs.

Bind once per declared (kind, rank) pair. Allocate and charge each view
only on its owner. Keep private headroom and require a preparation receipt
for **every** execution rank, including a receipt with zero mapped bytes on
compute-only ranks. Reattachment requires the same device map and the exact
participant set for each kind. An equally sized replacement shard on a
different rank cannot adopt the old state.

Attach one ring pair per connection. Replacing either ring requires a new
session. On Linux the Rust and Python listeners share a device and inode
guard when reclaiming stale socket paths. Their datagram probes leave the
single stream accept available for the master. Cleanup preserves a pathname
that now belongs to another listener.

## Control frames

| Offset | Field | Constraint |
| ---: | --- | --- |
| 0 | body_len u32 | UTF-8 JSON bytes, at most 4 MiB |
| 4 | kind u16 | Request 1, reply 2 |
| 6 | flags u16 | Zero |
| 8 | rpc_id u64 | Increasing nonzero request number, echoed by reply |
| 16 | fd_count u16 | 0 through 64 |
| 18 | reserved [6] | All zero |

Kinds 1 and 2 are request and reply. Flags and reserved bytes are zero.
Cap the body at 4 MiB and descriptor count at 64 per frame. Follow the body
with one `0x66` marker carrying exactly the declared descriptors when the
count is nonzero. Use one writer for the entire frame and a bounded
incremental reader. Receive ancillary data with close-on-exec, validate
truncation, purpose, length, access, seals and device, and close every
unclaimed FD on all exits. Never pass process-local FD numbers as handles.
The sender retains its own references until retirement. Attachment and
extension handlers take ownership of received descriptors on entry, even
on failure. Closing a descriptor twice can close an unrelated resource
after its number has been reused.

A health check before activation can report a live coordinator and its
current session state. It must return `ready=false` until activation
succeeds. The selected plan ID must match at ring attachment, preparation
and activation. Command submission starts only after `Ready` and stops
when shutdown starts.

Only the node initiates RPCs. Use replies for reverse exports. Serialize
state transitions and mapping mutations. Allow independently correlated
read-only probes. The I/O owner must keep consuming replies and servicing
ring wakeups while a worker prepares. A timed-out probe leaves a bounded
tombstone until its reply is consumed or the session closes. Unknown replies,
partial-frame timeout, invalid framing or exhausted tombstone capacity close
the session. An indeterminate mutation fences the session and its resources.
A duplicate reply for an already buffered RPC is a protocol error.
The Rust client consumes delayed replies in `poll_events` even during
ring inactivity. Include `control_deadline()` in the next reactor wakeup
to bound a partial reply. Python callers must close the socket on a fatal
mux error. The Rust mux immediately closes unclaimed descriptors, including
those buffered for other RPCs, and refuses reuse after a fatal error.
An RPC ID alone cannot undo executed work. Explicit application rejection
must specify whether any resource was bound. A partial bind requires unwind
or fencing before reuse.

## Shared rings

The sealed memfd starts with a 576-byte header containing the ASCII magic `KEELIPC1`, version 1, ring offsets and capacities, and two 256-byte control blocks. Each ring has one producer and one consumer. The master writes commands and reads completions. Each capacity must be a multiple of 8 in the range 4 KiB through 64 MiB. The Rust client defaults to 4 MiB per ring.

Each record starts with `total_bytes: u32`, `tag: u16`, and `flags: u16` (zero). The length includes the header and zero padding to the next multiple of eight. A record MUST fit in one contiguous region. When a record would cross the end, consume the remainder with a padding record (tag 0) and resume at byte zero. A producer may publish padding and still have to retry the original submission.

Keep `head`, `tail`, `data_wait`, and `space_wait` as atomic 64-bit values on separate cache lines. Track progress in bytes and reduce the cursor modulo capacity for addressing. The producer publishes payload writes with a release store to `tail`. The consumer acquires `tail` before reading and publishes `head` after reading. Before sleeping, arm the appropriate wait flag, issue a full fence, and recheck the cursor. The publishing side fences after its cursor update and signals the eventfd when it clears an armed flag. See the [ring implementation](../../crates/keel-engine-protocol/src/ipc/ring.rs) for the paired memory barriers. Always drain the ring on wakeup. Event counts can differ from record counts.

Route wakeups to the waiting process. The command eventfd wakes the engine
for new commands **and free completion space**. The completion eventfd wakes
the master for new completions **and free command space**. Both data waits
start armed. Consume the wakeup before checking the rings, retry a pending
write and service control even when the output ring stays full. A space
notification can cover just one record. Arm again if the retry still fails.

When a completion cannot fit, retain the issued group's replies in FIFO
order, service control and flush pending replies before taking new commands.
During draining shutdown the master consumes events while waiting for the
correlated acknowledgement. The client preserves those events for subsequent
budgeted polls and reports a missing or invalid reply after child cleanup.
The control timeout covers the entire exchange. A draining coordinator
must finish outstanding step and auxiliary work and send a terminal
receipt for each accepted request. It can cancel unfinished streams
without waiting for additional credit. The master checks for missing
receipts after reading the acknowledgement and the remaining ring records.
A closed session permits polling retained events only.

For byte-limited Rust reactors, `EngineClient::submit_counted` returns the
size of the published record. `poll_one_counted` appends at most one event
and returns the same continuation flag as `poll_events` plus the record
size, or zero bytes for an empty poll. Both sizes include the header and
exclude wrap padding. A full ring leaves the command unsubmitted.

## Ring tags

The fixed sizes below exclude the outer 8-byte record header and variable data.

| Tag | Direction | Type | Fixed bytes | Payload |
| ---: | --- | --- | ---: | --- |
| 0 | Both | Padding | 0 | Wrap to the beginning of the ring |
| 1 | Command | StepSubmit | 24 | Ticket, operations and optional step |
| 2 | Event | StepDone | 32 | Operation statuses, write receipts and ordered results |
| 3 | Command | RequestStart | 104 | Attempt, role, scope, prompt, generation, cut and credit |
| 4 | Event | RequestDecision | 32 | Accept or definitive refusal |
| 5 | Command | RequestCancel | 16 | Stream and reason |
| 6 | Event | RequestDelta | 48 | Sequence, first index, prompt progress, tokens and scores |
| 7 | Command | Credit | 24 | Absolute token and byte limits |
| 8 | Event | RequestEnd | 80 | Next sequence, final count, outcome, usage and optional producer cut |
| 9 | Command | AuxSubmit | 40 | Task schema, slices, keys, dependencies and metadata |
| 10 | Event | AuxDone | 24 | Per-item results, valid ranges and reader release |
| 11 | Command | TransferCommand | 88 | Ticket, transfer ID, operation, generations, digest, ranges and handle |
| 12 | Event | TransferResult | 88 | Echoed identity, status, generation, bytes, handle and failure |
| 13 | Command | CacheSync | 32 | Feed incarnation, sequence watermark, operation and scope |
| 14 | Event | CacheEvent | 80 | Scope, group, medium, namespace, parent, depth and keys |
| 15 | Command | AuxCancel | 16 | Ticket and reason, still requires AuxDone |
| 16 | Event | Pressure | 72 | Incarnation, sequence, interval, throttle, counters and optional free space |

Step, auxiliary and transfer submissions share a strictly increasing ticket
sequence within a session. A failed push can retry the same ticket until a
later ticket succeeds. Cancellation refers to the original ticket. Keel assigns wire tickets
at publication so locally scheduled steps can interleave with queued
auxiliary or transfer commands. The runtime translates live auxiliary
dependencies and cancellations to wire tickets and returns the caller's
ticket in the corresponding notice.

Match completions by ticket across families. With
`aux.independent_execution = false` the coordinator retires each auxiliary
command before running a later step from the same ring read. This protects
embedding visibility and eviction order. With independent execution enabled
an auxiliary result may arrive on either side of a text result.

## Step and generation records

A slot operation starts with a 16-byte header containing opcode, flags, body size and a slot reference (index and acquisition generation). Acquire, MapPages, Restore, Save and Release have fixed bodies of 48, 24, 72, 24 and 8 bytes respectively. Restore preserves the original output budget and retained history. A StepBatch starts with 48 bytes. Each 72-byte member specifies the action, input source, optional predecessor, position, protected extent, output bound and token and extension slices. Each result starts with 40 bytes. Return a status for every operation, including submissions without members. A 56-byte transfer range names one part, source and destination ranks and generations, logical interval and byte extent.

Return one status per operation and one result per member in submission
order, including faults and skipped members. Match each operation index
and every slot index and generation. Reject an inconsistent completion
before applying any of its effects. Media failures use the corresponding
`AuxDone` item status.

Keep a typed `GenerationSpec` from preprocessing to admission. Its IPC
fixed portion is `prompt_len:u64, seed:u64, max_new_tokens:u32,
temperature:f32, top_p:f32, top_k:i32, eos_count:u32, stop_count:u32,
ext_bytes:u32, reserved:u32`, then u32 EOS IDs, u32 stop IDs, then the
extension area aligned to eight bytes. Use the same encoding for request
start and step acquire. The maximum is always the **original** output
budget. Reject empty prompts after model normalization, non-finite values,
invalid IDs, duplicates within lists and unsupported combinations.
Temperature zero means greedy and top-k minus one disables that filter.
Resolve model defaults before admission. Do not let a backend template
inject tokens or replace the seed, stops or sampling defaults.

The continuation header occupies 144 bytes. See [state at a cut](../architecture/engine-contract.md#state-at-a-cut) for the pending input, RNG state and snapshots. Use [extension records](engine-extensions.md) for additional negotiated semantics supplied by the model adapter.

## Flow control

All odd tags are commands. Padding is zero. Encode little-endian, with
u32 counts and byte lengths unless stated. Use zero reserved bytes, explicit
offset units and no native pointers or implicit struct padding. Validate
checked arithmetic, bounds, enum values, uniqueness, maximum output size and
exact consumption including zero ring padding before accessing any slice.
A record must fit contiguously. Use a typed buffer slice for large prompts,
artifacts and continuation state. Do not fragment a command across records.

- Negotiate independent limits for active requests, unretired tickets,
  transfer grants, auxiliary tasks, unconsumed output tokens and bytes.
  Include operations-only submissions. Compute worst-case result bytes
  including scores before accepting work. Split oversized plans before
  publication. Reject a single impossible member with a typed size error.
- Bound queue memory as well as counts. Reserve writer capacity for
  cancels, credits, completions and terminals. Schedule these ahead of
  **unpublished** ordinary work while preserving causal order for each
  stream. Drain inbound records even when blocked writing. Cache events
  may be coalesced only with a gap/reset signal. Never drop a completion.
- A full ring leaves the command unpublished, even if padding advanced
  the cursor. Retry after a space wakeup. Once published, retain its
  dependencies until completion or a proven fence. Retry a blocked result
  using the same bytes. Never execute a published operation twice.
- Step completions are FIFO among steps. Other families may interleave.
  Results for a stream follow its own sequence. Cross-family dependencies
  require explicit completion or a named predecessor. Control and data
  channels have no implicit ordering. Detach and shutdown use a drain
  barrier covering every family.

### Binding geometry

Validate the advertised layout, ordered rank groups, replication flag and
directed routes for every binding. An omitted sharding record denotes the
default physical layout. All ranks occupying the same position in alternate
allocation groups must have identical payload semantics, including dtype,
packing and ordered part identifiers and lengths. Their offsets can vary.

Each part occupies a half-open interval per slot. With equal strides,
compare the later plane's first interval with the two nearest slots of the
earlier plane, regardless of the offset in slots. Touching boundaries are
valid. Different strides require disjoint bounding ranges.
