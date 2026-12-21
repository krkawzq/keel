# Constrained decoding

[`keel-constraints`](../../crates/keel-constraints/src/lib.rs) separates
declaration admission from per-session compilation and mask scheduling.
A host can use either side independently. The optional pool adds supervised
CPU subprocesses and an in-memory program store to preprocessing. The host
supplies a Fabric and the local compiler command.

| Cargo features | API | Direct Keel dependencies |
| --- | --- | --- |
| `schema` | `Constraint`, `ControlGate`, `schema`, `policy::SchemaPolicy` | `keel-protocol` |
| `runtime` | `runtime::ConstraintController`, `runtime::AuxPort`, `cursor::Cursor` | `keel-engine-protocol` |
| Both (default) | Adds `wire::SerializedConstraint`, conversion and encoding helpers | Both protocols |
| `pool` | `pool::ProgramPool`, `compiler::CompilerPool`, `distribution::{Publisher, Broker}` | Engine protocol and transport |

The renderer exports the declaration types. Preprocessing exports the
serialized representation. Model adapters supply the supported schema
vocabulary and output rules through `keel_models::custom::schema`.
These paths refer to the same types. The protocol crates own message
definitions, framing and compatibility checks.

## Admit a declaration

Run `schema::validate` on the normalized request before tool selection.
It charges a shared structural and expansion budget across the tools and
response schema. Map a rejection's field and message to the host's error
format. An adapter can then project its supported subset with `SchemaPolicy`.
Projection caches shared local reference paths for one immutable schema.
The full path length counts toward the adapter depth limit on every use.
Local validator compilation resolves references within the document.
See the [HTTP limits](../reference/http-api.md) for the request policy.

For a portable job, use `wire::encode_declaration` to borrow a declaration
or `wire::encode_options` to supply a standard record. Keep model-specific
tool rendering and trigger selection in the adapter. Admission checks
cannot bound the cost of every compiler or every subsequent mask.

## Compile on a preprocessing worker

Enable the [compiler pool](../reference/configuration.md#constraint-compiler-pool)
on the workers and enforce compilation on the router. A configured worker
starts its own pool once. The existing preprocessing locator distributes
requests among workers. Concurrent requests with the same encoded declaration
on a worker share one compilation. A weak index lets late subscribers reuse
a completed program until publication, including when the first subscriber
has not resumed yet. The last owner releases the staging charge and index
entry. Failures are never indexed. Independent workers have separate caches.
The exact input includes the fallback, activation, triggers and format.
The preprocessor instance and its immutable model select the compiler domain.

After tokenization and adapter projection, a constrained job must obtain a
program before reaching the Router. Token counting and unconstrained jobs
bypass the compiler. The async handler submits on the compute lane, awaits
the shared result without occupying a compute thread, then publishes on
the lane. The blocking interface is intended for dedicated worker threads.
Embedders pass an optional Fabric and advertised address as the last argument
to `keel_preprocess::build_handler` and handle startup errors.

The serving host implements `CompilerHost` on the worker's compute pool.
When the pool has CPU affinity, the supervisor and all child launches use
the union of the worker masks, including after a process failure. Unpinned
workers inherit the launching thread's mask. A supervisor acquires one
external compute permit before starting a process and keeps it through
readiness. Each distinct compilation borrows one permit from the same pool.
It covers the exchange through its complete response or retirement of a
failed process. Queued or coalesced callers, idle helpers and restart backoff
hold no permit. The budget counts active jobs. It cannot enforce how many
native threads a compiler implementation uses inside one job.

Synchronous preprocessing yields its worker permit during helper startup
and while awaiting a shared result. The compiler deadline includes waiting
for compute capacity. Expiry or cancellation before dispatch leaves the
warm process reusable. The nonblocking heartbeat snapshot counts jobs
waiting for CPU as queued work. An unavailable snapshot contributes no
compiler sample for that heartbeat.

Standalone `CompilerPool::new` and `ProgramPool::new` use independent
capacity. An embedder can supply a `CompilerHost` through `with_host`.
A custom thread scheduler without external permit support keeps the
independent compiler allowance while still applying worker affinity.

Each worker starts the configured executable directly with CUDA hidden.
The binary stdout channel opens with `KCP1`. The host sends a little-endian
32-bit length and a standard binary constraint. The compiler returns a
length and an opaque portable program. Zero reports a rejected declaration.
Malformed framing or deadline expiry retires the child. A supervisor backs
off between 100 ms and 10 s while restoring that worker. A cancelled
last subscriber can retire the child. Already running helpers continue
serving other keys. Supervisors suppress user-controlled child diagnostics.

| Limit | Behavior |
| --- | --- |
| One active declaration per helper; 16 distinct waiting keys per compiler pool by default (`queue_depth` 0–64), and up to 256 waiters per declaration | A FIFO queue absorbs short bursts within the original compile deadline. When all helpers are down, new keys fail immediately. The gateway can still submit ordinary traffic. |
| 16,384 distinct keys in flight or staged, 128 MiB per program, up to the smaller of 512 MiB and `cache_bytes` awaiting publication per pool | Admission charges the response before allocating its body. Shared waiters charge it once. |
| 4,096 hot declaration keys, 16,384 published programs, 65,536 tracked request leases | Keep an immutable region while in use. Prefer unused entries during reclamation. |
| Four broker threads per bound replica, 256 MiB verified cache and 512 MiB transfer staging | Serve registered digests over an abstract Unix socket to the engine user. Track up to 16,384 digests and three sources or generations per digest. |

The Router forwards a small opaque reference, including the program digest
and guarded Fabric export. Only trusted preprocessors can supply references.
The destination reads directly over the selected Fabric data path. A local
broker verifies the bytes and returns them to the engine over an abstract
Unix socket. Device tables are installed by each participating rank.
Neither the control plane nor a shared filesystem stages the bulk bytes.
An engine declaring `compiled_v1` must provide asynchronous installation.
The consumer verifies the program identity, including vocabulary, compiler
and codec, before creating a cursor. Unavailable or incompatible programs
fail the job. An unconfirmed transfer keeps its staging reservation.

A publication has one lease per logical job. Gateway termination releases
it using the request and trace identifiers. Publication failures, cancelled
delivery and duplicate releases are isolated. Lost releases rely on
`retention_ms`. Set this longer than the longest interval from publication
through queueing and retries. The TTL remains a hard availability boundary.
A cut carries the immutable program and cursor independently of that lease.
The `constraint.program` event records admission outcome, duration, staged
bytes and aggregate compiler activity. The handler also exposes
`compiler_stats()`. Monitor saturation and recovery before increasing worker
counts. Retain the structural request budgets even with process isolation.

## Drive a session

1. Bind a fresh controller to the selected plan and the session's extension
   registry. Missing or mismatched descriptors disable the corresponding
   asynchronous operation. Rebind after replacement using the new registry.
2. Submit speculative warmups with `enqueue_precompile`. On activation,
   `activate_compile` joins pending work or requests a fresh admission check.
   A request awaiting a mask uses `enqueue_prepare` with its slot generation,
   epoch and committed position.
3. Implement `AuxPort` over the same ticket allocator and command ring as the
   other tasks. Pass other components' occupied credits to `drive_submits`.
   A full ring or ticket allocator preserves queued work. Deliver each completion to
   `take_aux_done` and check request or slot ownership before advancing.
4. Call `on_seq_end` for cancellation and completion. Drain outstanding
   receipts before recycling a session. Expiring a compilation detaches
   its waiters. The ticket retains credit until its cancellation settles.
   The controller indexes pending cancellations by ticket and outstanding
   tasks by owner and submission time. A late receipt for a cancelled
   generation cannot release another generation's waiters.

The [extension specification](../protocols/engine-extensions.md#asynchronous-constraints)
defines the records and replay rules. The [engine](engine.md) owns
admission, watchdogs and which sequences can join a step.

## Restore a request

`Cursor` encodes the scheduler's device, host or host self-loop state.
Its checkpoint does not by itself prove that sampling may continue.
An engine restores its immutable grammar program, matcher history,
activation and next mask at the same cut. A mismatched cursor, vocabulary,
codec or program must fail the inactive import before output is authorized.

An external engine such as the vLLM overlay (`engines/vllm/`) implements these protocols in its own
language. The overlay and the Keel crates do not need each other's source tree to build.
XGrammar, DSML and model-specific program loaders remain backend components.
Only interoperability tests select a separate checkout at run time.
The [test guide](../development/testing.md) describes the fixtures.
