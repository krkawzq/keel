# Optional committed cuts for Step engines

The protocol module [elastic.rs](src/elastic.rs) defines the version 1 JSON
types. [ext.rs](src/ext.rs) lists the exact descriptors. Enable the CPU mock
with `MockConfig { exact_resume: true, ..Default::default() }`. An ordinary
session sends no additional request or step record. Offer, Plan, Ready,
`core_v1.json`, its digest, and the generated C header remain unchanged.

## Bindings

All records have Control scope, bidirectional request/reply, singleton
cardinality, required semantics when selected, zero FDs except for the map request and bulk cuts,
and a 1 MiB limit on each JSON value. The descriptor digest is SHA-256 of
the UTF-8 string `std.<name>:elastic-json-v1`. Resolve the dense ID in each
session independently. Calls require Active. Use the existing ExtCall RPC
ID and mutation rules. Only a positive Unapplied error permits rollback of
a requested mutation. Indeterminate outcomes require a session fence.
Every slot reply echoes the session-local slot number and generation.
Check both before consuming a receipt. Only the logical receipt is portable.
While a freeze is outstanding, other mutations must wait. Read-only probes
retain their independent RPC IDs and bounded timeout tombstones.

| Record | Request key | Reply key | Mutates |
| --- | --- | --- | --- |
| std.slot_freeze | freeze_slot | frozen | yes |
| std.cut_receipt | export_slot_state | exported | no |
| std.resume_manifest | import_slot_inactive | applied | yes |
| std.cut_receipt_fd | export_slot_state | exported_fd | no |
| std.resume_manifest_fd | import_fd | applied | yes |
| std.slot_activate | activate_slot | applied | yes |
| std.slot_thaw | thaw_slot or abort_import | applied | yes |
| std.profile_activation | profile or reconfigure_profile | ResidentProfile | yes |

### Bulk cuts over local IPC

Negotiate the two bulk descriptors using the same digest rule as the other
controls. A client uses the corresponding FD operation whenever bound.
An inline peer remains subject to the original size limits. No checkpoint
file path, device address, pickle object or cross-node FD enters a message.
The JSON control envelope remains bounded by 1 MiB.

* `std.cut_receipt_fd` takes zero request FDs and returns one reply FD.
  The result is `{"exported_fd":{"slot":{"slot":3,"generation":7},"state_bytes":N}}`.
  Read exactly N bytes of state from offset zero. Compare their digest with
  the immutable freeze receipt before publishing the cut.
* `std.resume_manifest_fd` takes one request FD and returns zero reply FDs.
  The request is `{"import_fd":{"metadata_bytes":M,"state_bytes":N}}`.
  The FD contains M bytes of compact UTF-8 JSON followed by N raw state bytes.
  The metadata object has the fields of the inner `import_slot_inactive`
  record excluding `state`. Recheck the receipt, manifest and all rank
  commitments before activation. The reply is the usual `applied` receipt.
* The freeze request and the bulk import metadata can include `media`,
  an ordered array of unique `[digest_hex, rows]` pairs for embeddings
  still needed at the cut. Omit it when empty. The state codec carries the
  corresponding data. An engine must reject unsupported media before freezing.

The sender writes an anonymous memfd and seals it with WRITE, GROW, SHRINK
and SEAL before transferring it via SCM_RIGHTS. Verify all seals, exact
size, positive lengths, N at most 128 MiB, and M at most 16 MiB before
allocating the sections. The manifest can use up to 8 MiB within M.
Use positional reads because a descriptor transfer shares the open file
offset. Each side closes its own descriptors on success and failure.
A descriptor transfer alone does not authorize publication or activation.

### Segmented KV bindings

A fixed-stride, node-owned `RegionBinding` may include `segmented`. Omit the
field for a contiguous allocation. The descriptor contains `base_slots` and
`total_slots` (u32 per rank), `granularity` (u64), `ext_initially_mapped`
(bool), `planes` (ordered triples of u64 fields `va_offset`, `base_len`,
`ext_len`), `base_alloc_len` and `ext_alloc_len` (u64 sums). The binding
covers the full VA and slot count. Each plane has an independent base
allocation and an optional independent extension allocation. Map each
entire allocation at handle offset zero, at VA offsets `va_offset` and
`va_offset + base_len` respectively. The CUDA descriptor describes the
first base allocation. Use `backing_extent` for the reservation size.

For N planes, BindRegion sends N base FDs in declared plane order, followed
by N extension FDs in the same order only when `ext_initially_mapped` is
true. The frame must fit `CTRL_MAX_FDS`. The CPU mock duplicates the full
host memfd and enforces the same FD counts and active slot bounds.

Both extent calls are mutating singletons with flat JSON objects. Use the
selected schema ID. Each reply
has zero descriptors. Validate all echoes and the active count before
publishing. The physical mapping generation is independent of the graph VA.

| Extension | Request fields | Request FDs | Successful reply fields |
|---|---|---|---|
| `std.kv_extent_unmap` | `region_id:u32, region_gen:u32, rank:u32, mapping_gen:u64` | 0 | `ok:true, region_id, rank, mapping_gen, active_slots:u32, ext_mapped:false` |
| `std.kv_extent_map` | Same plus `plane_index:u32, ext_alloc_len:u64` | 1 extension FD via SCM_RIGHTS | Same with echoed `plane_index` and `ext_mapped:bool` |

For each region and rank, send one map per zero-based plane index with
the same `mapping_gen`. Set `ext_alloc_len` to that plane's `ext_len`.
Send the index explicitly. Single-plane requests can default to zero.
Partial maps report `base_slots` and `ext_mapped=false`. Only the final
plane reports `total_slots` and `ext_mapped=true`. Publish the expanded
capacity after every rank confirms completion. One unmap per region and
rank clears all mapped extension planes, including partial maps during
rollback, and reports `base_slots`.

### Resident profiles

The profile record is independent. To exercise it on the CPU mock, add
the profile descriptor from `ext::elastic_descriptors()` to `MockConfig.extensions`.
The source requires freeze, receipt and thaw. The destination requires manifest,
activate and thaw. Both require exact continuation. A Request engine can
decline the entire interface. Do not infer eligibility from a cache hit or
from ordinary P/D handoff support.

Profile activation uses the negotiated `std.profile_activation` schema ID.
Both calls use `mutating: true`, even the query. The `params` object contains
one action key. The reply result is a direct `ResidentProfile` object.

```json
{"profile":{}}
```

```json
{"reconfigure_profile":{"role":"produce","profile_generation":3,"mapping_generation":1,"max_rows":16384,"max_members":256,"require_graph":false,"require_vision":true}}
```

Use the nonzero generations from the query verbatim. The peer owns any
translation to its internal counters. Omit both limits for engine defaults.
A successful role change increments the profile generation by one and
preserves the replica digest and mapping generation. The engine receipt
digest stays local. The CPU mock accepts `fail_next_profile` for one
Unapplied rejection or `reject_profiles` for persistent rejection. See
[role publication](../../docs/protocols/control-plane.md) for the live retry policy
and the registration sent to the router.

Slot params and result values are externally tagged objects. A target can
receive the following activation after its import has succeeded.

```json
{"activate_slot":{"slot":{"slot":3,"generation":7},"owner_epoch":19}}
```

```json
{"applied":{"slot":{"slot":3,"generation":7},"owner_epoch":19}}
```

## State and integrity

A prompt cut has no retained sample and can have a cursor below the protected
end during replay. A generation cut stores the last retained token as the
sole pending input at P + g − 1. The retained list already contains that
sample. Never append it again on restore. The external request supplies the
original prompt, sampling configuration and finish controls. Verify SHA-256
of the little-endian u32 prompt and the compact JSON tuple of SamplingParams,
portable generation options bytes, top-logprobs count and original budget.
Build GenerationSpec again against the target registry.

An inline manifest is at most 256 KiB and the inline engine payload is at
most 128 KiB before JSON array expansion. For larger jobs use the
[bulk cut bindings](#bulk-cuts-over-local-ipc). The section lengths
count compact UTF-8 JSON bytes in logical, execution, memory, components,
output order. The total counts those sections and the raw engine bytes.
The manifest ID hashes the compact JSON array of version, the five sections
and integrity with an all-zero ID. Use the declaration order and scalar
encoding of serde_json. The receipt binds the raw state digest. Each
component also binds its content digest. The namespace hashes the tenant.
A digest detects corruption. The caller must authenticate the source and
authorize both the target and the ownership transition.

The core frame length is bounded before reading its body. For negotiated cut
IDs the reader checks large JSON values and their nested manifest and byte
arrays before expanding them into JSON objects. Senders count encoded bytes
before materializing the control value. Fixed-page destination maps also
share the 1 MiB control limit. The receiver verifies the manifest and state
again before writing pages.

The fixed-page mock stores two little-endian u64 words for the rolling KV
and penalty history fingerprints followed by the complete CPU page planes
in logical page and placement order. A partial page is private. Its valid
token count is in Memory. The draw counter equals retained output count.
The codec identity covers the mock's sampling script, score script, vocabulary
settings, speculation configuration and page layout parameters. The destination
validates all ranges before copying. A fresh destination generation, private
pages and the reconstructed local spec travel only in the import RPC.

## Owner loop

Call `begin_freeze` between scheduling passes, continue ordinary polling and
call `poll_frozen` after processing feedback. A pending result leaves the
member excluded. The journal tracks submitted ops and members. Acquire and
map alone may settle an unpublished first batch. Finish accepted prompt and
Verify work before freezing. The backend's Frozen reply certifies all writes
and removal of provisional drafts without changing draw state. A terminal
outcome takes the ordinary release path. A parser retry invalidates the cut.
The owner advances the output epoch immediately and waits for outstanding
mutations before thawing and rewinding. Poll until the live freeze receipt
arrives even when another request has received retry feedback. The pending
sample and its requested scores must agree with the committed output.

The freeze acknowledgement uses the control socket readiness and deadline.
Other cold controls use synchronous ExtCall outside batch planning. A lost
export reply can be retried. Keep the source frozen after export. After an
unapplied import or a confirmed abort the incumbent can thaw. Never thaw
after transferring ownership. The caller owns parking, cut expiry, deadlines,
old executor retirement and prevention of simultaneous writers.

Supply an OutputFence for any asynchronous writer, including writers with
pending work that do not use terminal feedback. A synchronous sink must have
accepted every publication. The target verifies the output attachment by
manifest ID before accepting a restored writer. A provider must settle its
callbacks, bound its snapshot, and release inactive reservations on sequence
end. Unknown components block movement. Imported state cannot schedule until
activation at the reserved owner epoch. Only successful advancing completion
consumes the initial priority. Ring backpressure, ops and Draft leave it set.
The caller serializes operations by request and must discard stale commands
before reusing an ID. An inactive ledger cannot publish or abort the incumbent
writer. A target skips free slots with deferred or outstanding ring releases.
A rejected abort retains the reservation until a confirmed abort or fence.

Local text grants support fixed pages or state-only CPU storage. Managed
imports require a fresh externally owned lease with fixed mappings, no
pending loads, no synthetic first token and a phase-compatible Produce or
Consume role. Release of an imported external lease belongs to the router.
The node freezes parser publication before requesting the engine cut. It
binds the confirmed Gateway sequence and portable output digest to the final
manifest before exposing a Fabric grant. See
[live request transfer](../../docs/components/qos.md#live-request-transfer).
Unrepresented media or constraint state, private replay adapters, replayed
prompt histories, byte arenas and reader or expiry restrictions requiring
a separate verifier remain unsupported. The mock does not advertise distributed or GPU
cuts. A prompt cut exactly at P with no sample requires a separately negotiated
sampling action and is rejected by the target. Managed sources thaw that
cut before transfer. A confirmed unapplied freeze returns `Unsupported`
for the affected member and releases its publication hold locally. Managed
polling completes only the named member's RPC. An indeterminate mutation
invalidates the session and quarantines the backing. Held and externally
managed sequences never enter local replay.
