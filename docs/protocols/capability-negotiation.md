# Capability negotiation

Use three immutable records. `Offer` describes what the engine can implement,
`Plan` selects one configuration, and `Ready` attests to what every rank
prepared. Build the router's `Registration` from the accepted receipt. Keep
device handles, process-local IDs, rank budgets and extension dispatch tables
local. Use typed fields instead of round-tripping a capabilities JSON string
through the cluster protocol.

| Plan field | Meaning |
| --- | --- |
| `identity` | Model revision and weights fingerprint, tokenizer and control-token identity, vocabulary, numerical configuration, active adapter identity, rank topology (`world_size`, `tp_size`, `pp_size`), prefix/handoff fingerprints and build ID. Distinguish synthetic execution. |
| `execution` | `Request { max_active, max_queued, max_delta_tokens, resume }` or `Step { modes, page_tokens, max_members, max_rows, max_tickets, max_chain_depth, device_cursor_resolution, speculation, shapes, supports_masked_padding, scheduling }`. |
| `roles` | Set of `Generate` (whole request), `Produce` (P), `Consume` (D). Map deployment roles to allowed operations. A local hybrid needs Generate. Remote edges need Produce and Consume. Mixed is an independent step optimization. |
| `cache` | `Private`, `Leased` (engine issues temporary block grants), or `Managed` (Keel assigns pages). Optional observation feed and explicit reuse, persistence, replay and handoff contracts. |
| `backing` | `Internal`, `EngineExport` or `NodeAllocation`. The last two describe which side supplies shareable regions. Each records memory kind and import mechanism. |
| `movement` | Supported operations per direction and route, including prefix, live handoff, host store/load and early range copies. Each uses Fabric or a named native connector with matching endpoint semantics. |
| `generation` | Supported policies and combinations, score limits, constraint formats, exact resume capabilities, stop semantics and RNG identity. |
| `aux` | Auxiliary execution policy (`independent_execution`, `max_concurrency`), input formats and required components. |
| `limits` | `LocalLimits` upper bounds: `max_context_tokens`, `max_prompt_tokens`, `max_active_requests`, `max_unretired_tickets`, `max_transfer_grants`, `max_aux_tasks`, `max_unconsumed_tokens` and `max_unconsumed_bytes`. |
| `extensions` | Selected extension descriptors with schema identities, size limits, cardinality, direction and scope. |
| `resources` | `ResourcesSpec`: `strict_graph_capture`, `allow_eager_fallback_shapes`, `requires_kv_preservation` and `reserved_private_peak_bytes`. Rank memory inventory and KV kind geometry are advertised on `Offer` (`memory` and `kv_kinds`) and bound via `RegionBinding`. |

## Legal combinations

| Execution | Cache | Backing | Allowed movement |
| --- | --- | --- | --- |
| Request | Private | Internal | None. Optional observed locality. |
| Request | Leased | Internal | Native connector under explicit source and destination grants. |
| Request | Leased | EngineExport | Fabric over leased ranges. The engine remains the allocator. |
| Step | Managed | NodeAllocation or EngineExport | Local only or Fabric. For EngineExport the engine permanently delegates slot assignment for the session. |

Reject other combinations. There is one writer for each slot allocator. No
engine may compact or recycle a delegated slot. A connector that cannot pin
or fence a grant stays private. Observation is optional even for a transfer
engine. Host offload requires a separate store/load capability. Request
engines need no step modes, graph data or fictitious pages. A managed engine
must have complete geometry for every required kind. Validate the selected
role against the model, deployment tier, component set and recovery policy
before allocating resources.

## Establish a session

1. `Hello → Offer` exchanges a fresh session nonce, the exact core schema
   digest, build and model identity, and local limits. Keep the existing
   inherited FD and Unix listener entry points. Reject mismatched schemas
   before sending a descriptor. Bind the socket to the expected local peer.
2. `Select(plan_id, plan) → Selected` freezes the execution path, roles,
   required semantic features, per-direction limits and extension table.
   Unsupported requirements fail here. Allocate rings and attach required
   component storage. Complete rank initialization and acquire the memory
   plan described below. Omit KV binding for internal storage.
3. `Prepare(plan_id, purpose, binding_digest) → Prepared` completes binding,
   warmup and capture. Purpose is Fresh or Reattach; roles are frozen by
   `Select` in `Plan.roles` rather than passed on `Prepare` or `Prepared`.
   Check rank identities, allocation receipts, effective limits,
   coverage of required shapes and preservation receipts. A plan can permit
   eager fallback for specified shapes. Report actual captures separately.
4. `Activate(plan_id) → Ready` requires all accepted bindings, live
   components, health and usable transport. Only now register with the
   router. Until registration succeeds, reject cluster work. Drain in
   reverse order on registration failure. Changing scheduler owner,
   geometry, weights or required schemas needs a new session.

A coordinator validates identical semantic fields across ranks, retains
rank-local geometry and budgets, takes minima for common upper limits and
intersects **complete shape tuples**. A shape includes mode, member count,
token rows, context class, speculative width and variant. Never form the
Cartesian product of separately reported dimensions. Missing evidence means
unknown, an empty capture set means none. Strict graph execution requires
evidence for every selected tuple, including padding and mask rules.
A partial TP receipt fails preparation. Report per-rank failures and keep
rank-zero sampling as a result collection optimization only.

## Cache schema

Each managed kind has a dense ID, name, coverage, schema and geometry for
each [participating rank](engine-ipc.md#state-participants-and-preparation).
The [schema validator](../../crates/keel-engine-protocol/src/profile.rs)
checks storage and sharding. A fixed page has named parts with declared dtype
and packing. A byte arena has power-of-two alignment, a maximum object size
and an optional arena bound. Only request-state kinds can declare independent
or reusable snapshots. Rank groups must form disjoint equal-width shards.
A virtual page maps to one group by remainder and one row by integer division.

A fixed `EveryPage` kind whose ranks all store bit-identical bytes can set
`replicated: true`. This requires identical dtype, packing, part IDs and
part lengths across the ranks. It excludes rank groups and the
`contiguous_shards` planner, which would concatenate duplicate payloads.
A replicated kind can name its layout and declare a model conversion to a
different layout. Its planner must also handle canonical single-rank backing
for [persistent tiers](../architecture/kv-cache.md#planning-and-executing-copies).

## Heterogeneous execution edges

Check [locality, copy and continuation](../architecture/engine-contract.md#three-independent-compatibility-checks)
separately. A model adapter certifies prefix and continuation semantics.
Supply stable model, weight, tokenizer, control and numerical identities
across topologies only after certifying equivalence. The default Python
identity includes world size. Supply explicit `identity` fields to
`make_offer` for a certified cross-topology engine. Preserve separate
fingerprints for incompatible configurations. The router retains a domain's
identity while serving replicas leave and rejects collisions even if the
only remaining copies are on persistent tiers. Embedded capabilities without
a negotiated receipt use their own domain.

Each component resolves its own directed path. Matching layouts require
equivalent rank payloads and equal rank groups. Physical offsets and strides
can differ. Replicated layouts can vary in rank count. For a conversion,
both endpoints must advertise the same directed `from`, `to` and `planner`
tuple. The node verifies installed planners before publication. The mover
checks actual source and destination mappings before submission. No route
implies its reverse or a multi-hop path.

For example, a TP4 producer may replicate a component named `whole`. A
TP8 consumer may stripe it under `stripe`. To allow a one-way transfer,
both schemas include this route and the adapters install the named planner.

```json
{"from":"whole","to":"stripe","planner":"model_scatter"}
```

A managed Fabric handoff between different TP, PP or world sizes needs
explicit layout names or a replication guarantee for **every** kind,
including private continuation state. It also requires equal page size,
registration identity for locality, a shared handoff fingerprint, matching
generation and RNG semantics, and the producer and consumer roles. A Request consumer must advertise both exact continuation support and
exact generation resume. Connector seats are capped by the transfer grant
and unretired ticket limits as well as request capacity. An
opaque native connector has no per-kind conversion manifest and requires
matching topology and connector name. Local Hybrid generation needs no
remote route. Registration, role replacement and reattachment check the
same managed capability projection against the engine receipt. The
scheduler and capacity policies consume the same live receipt.

The router compiles directed edges between distinct registration classes
and between physical layouts. The matrices contain static eligibility only.
Changing a receipt rebinds the endpoint and refreshes both directions when
a class slot is reused. A valid edge does not bypass epoch checks, resource
grants or activation receipts.

## Memory planning and registration

Use **one physical budget per device** for node allocations. Attach the
final, fully backed regions before graph capture. Plan for post-attach
allocations and validate actual preparation. A single dummy page would
require a proof of every accessible address across planar slabs, tensors,
warmup kernels and captured variants. Changing slot count can move slab
bases. This design keeps addresses, capacities and strides fixed for the
entire active session.

### Node allocation

1. In `MemoryOffer` report rank, GPU UUID, allocation properties, current
   free bytes after synchronized persistent initialization, and an upper
   bound on additional live bytes at any instant through Prepare and
   serving. Include communication, graph pools, activation scratch, MoE,
   speculative logits, vision, component growth and allocator overhead.
   Report already resident weights and workspaces separately for diagnosis.
   Allocate predictable private workspaces before measuring. Explicitly
   reserve remaining peaks. Unknown required reserves fail planning.
2. Under a node-local device reservation transaction, resolve GPU UUIDs
   in each process. Sample device free space again. Group ranks and
   concurrent replica launches by physical device. Use one free-space
   sample per device and account for all outstanding unmaterialized
   commitments. Never sum per-rank free-memory reports for a shared GPU.
   Serialize bind transactions in stable UUID order. Reconcile reservations
   as bytes become resident to avoid double charging.
3. For candidate common page count N, construct the exact allocation list
   once with the [layout helpers](../../crates/keel-engine/src/layout.rs).
   Use N for EveryPage, configured B for Boundary and H for Handoff. Reject
   zero capacity for required kinds. Omit disabled optional kinds entirely.
   Include every rank and allocation, including fixed private snapshots.
4. Use the [driver allocation properties](../../crates/keel-cuda/src/memory.rs)
   to query granularity per allocation, including handle type and GPUDirect
   flag. Share a pure allocation-size helper between planning and creation.
   The logical buffer length and the mapped physical charge are distinct.

```text
free[d]     = min(fresh node sample, relevant engine free samples)
safe[d]     = free[d] - other pending commitments - future private peaks
                      - node and transport reserves - safety margin
budget[d]   = min(safe[d], configured total KV cap if present)
charge[a]   = align_up(logical_bytes[a], allocation_granularity[a])
required[d] = sum(charge[a] for allocations a on device d)
fits(N)     = required[d] <= budget[d] for every d, and all rank caps hold
```

Use checked integer arithmetic. Negative headroom fails. Charge shared
allocation IDs once, including views spanning multiple kinds. For slot-major
storage the logical size is aligned slot stride times count. For layer-major
storage sum the aligned part slabs using their planned bases. Round each
physical allocation independently. Keep host RAM, pinned RAM and file
capacity in separate ledgers.

Auto sizing uses monotone binary search up to the minimum representable
slot and kernel limit, subject to the minimum viable context. Validate an
explicit N with the same predicate. Treat `--available-kv-bytes` as a
ceiling for all KV on the device, never a substitute for measured free
bytes. Remove per-kind floating-point splits. Use the identical plan for
allocation, binding and registration. Verify actual mapped lengths and
charges, then retain any unspent runtime reserve through service.

**Example.** With a 20 MiB budget after reserves, 2 MiB allocation
granularity, two separate every-page allocations of 3 and 1 MiB per slot,
and one 3 MiB handoff allocation, N = 4 costs 12 + 4 + 4 = 20 MiB.
N = 5 costs 16 + 6 + 4 = 26 MiB. A second device with 18 MiB allows
N = 3 at 10 + 4 + 4 = 18 MiB, so the common count is three.

A device sample cannot exclude external allocations or an underestimated
workspace. On allocation, registration, warmup, capture or final headroom
failure, fail the whole plan before publication. Return rank, device,
requested and charged bytes per kind, peak, reserve and failing operation.
Drain launched work, invalidate provisional registrations, detach mappings
and release owned allocations in reverse dependency order. A new attempt
uses a fresh plan. Never resize tensors beneath live graphs.

### Region ownership

| Resource | Binding and lifetime |
| --- | --- |
| Internal | The engine allocates its own memory and reports effective capacity. No node CUDA allocation, pool ID or physical region export. |
| NodeAllocation | The node allocates shareable host or VMM memory and sends BindRegion per rank. The node owns the backing until every engine mapping, Fabric registration and transfer is retired. |
| EngineExport | The engine allocates exportable storage. The node requests ExportRegion, imports a supported handle in its own context and registers the local mapping. The engine retains the allocation until Unbind completes. |

For Step scheduling with managed CUDA KV that requires GPUDirect RDMA,
use [`KvPoolSpec::select_plan`](../../crates/keel-engine/src/session.rs)
or pass that same pool specification to `SessionDriver::spawn_selected`.
Only `NodeAllocation` with `CudaVmmFd` is eligible, regardless of offer
order. Each rank must advertise GPUDirect support. The node registers
its original mapping with Fabric and sends the engine a shareable handle.
The imported alias can have different DMA rights. Registration failure
aborts the binding before publication. This requirement leaves host-only
and leased request sessions free to use their negotiated backing.

A replacement attaching a retained workspace selects the same backing
contract from its new offer. Reject a missing contract or lost GPUDirect
capability before rebinding any retained region. A cold launch negotiates
again with the requested pool specification.

A binding includes region generation, allocation and view IDs, rank, UUID,
kind, coverage, semantic part IDs, dtype and packing, slot count, backing
extent, offset, base, stride and length per part, access rights, alignment
and handle kind. Validate the last addressed byte with checked arithmetic,
reject overlapping writable views and verify exact descriptor counts.
Raw device addresses have process-local meaning. Ordinary allocator tensors
may lack an exportable handle. In that case reject EngineExport. Never
assume arbitrary allocator slabs can be shared safely.

Register only local mappings with Fabric and retain their owners through
[Layouts and RegionCatalog](../../crates/keel-engine/src/catalog.rs).
Publish remote descriptors with incarnation and region generation. Reject
stale imports. Require successful device RDMA registration when configured.
Report staging explicitly when allowed. A connector owns its own movement
and never receives fabricated Fabric descriptors.
