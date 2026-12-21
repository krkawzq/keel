# Framework boundaries

Keel is a set of embeddable Rust components. The application chooses a model,
an engine, policies and a lifecycle. A bundled deployment consumes the same
interfaces available to a downstream crate.

## Choose the smallest assembly

| Host responsibility | Start with | Owner of progress and shutdown |
| --- | --- | --- |
| Encode prompts, manage pages, schedule tasks or move bytes | Individual crates such as `keel-render`, `keel-pages`, `keel-runtime` and `keel-transport` | Application |
| Drive a router, node or replica | `RouterSource`, `NodeMasterSource`, `ReplicaSource` and the [runtime](../components/runtime.md) | Application event loop |
| Supply model behavior, policy and launch settings | [Profile and Deployment](adding-a-model.md#3-assemble-a-serving-path), `keel_serving::Serving` | Service supervisor controlled by the host |
| Launch a dedicated executable | `run` or `run_with_args` in the serving crate | CLI, including signals and exit codes |

For text-only models, use `keel-serving` directly. The
[custom module](../../crates/keel-models/src/custom/mod.rs) adds reusable
model helpers. Disable the model crate's default features when using only
those helpers. Distinguish [local readiness and routing readiness](adding-a-model.md#embed-a-service).
Choose one owner for process-wide recording, and join each supervisor
before reclaiming its resources.

## Place a new behavior

Start by describing the inputs, output and invariants without using the
name of a checkpoint, engine or hosting environment. Put reusable
algorithms in the lowest layer that owns those invariants. Keep decisions
specific to a checkpoint, wire format or business partner in adapters.

| Decision | Generic owner | Adapter responsibility |
| --- | --- | --- |
| Prompt partition and parsing | [Tokenization](../concepts/tokenization.md), rendering and stream lifecycle | Certify complete split patterns, implement output grammar and declare bounded diagnostic labels |
| Request placement | [Router policies](../../crates/keel-router/src/policy.rs) and [QoS](../components/qos.md) | Select policies and calibrated costs. Use direct router assembly for a different policy type |
| Batch selection | [BatchPolicy](../components/engine.md#extending-a-batch-policy) | Choose work and snapshot actions from the sequence and available resources |
| Auxiliary work | [Component hooks and ports](../components/engine.md#auxiliary-work-and-component-ports) | Expose typed input and tuning interfaces, report demand, reserve and release resources |
| Restore position and history | [Restore planner](../architecture/kv-cache.md#restore-policy) | Declare the ordered groups, alignment, residual proof and snapshot decoder |
| Slot allocation and partial copies | [Packing registry](../../crates/keel-engine/src/packing.rs) and transfer planners | Register physical plane widths, backing and metadata source before first use |
| Engine records | [Core IPC](../protocols/engine-ipc.md) and [extension registry](../protocols/engine-extensions.md) | Own vendor schemas, codecs, headers, mock validation and target-specific assertions |
| Relay negotiation | [Gateway](../components/gateway.md) | Install an optional SSE extension. Keep credentials, private headers and payload rules in the application |

## Design an extension

1. **Describe the capability at binding.** Compute the contract once from the
   selected engine plan and adapter settings. Validate the declaration before
   publishing the endpoint. Use stable IDs within the declared domain. Avoid
   looking up a model name, parsing a packing string or reading environment
   variables while selecting a batch.
2. **Share the decision.** Project the same validated facts to the router,
   node and local executor. Never infer permission to skip computation from
   a cache hit alone. A reusable physical page may still need replay to
   recover private state. Keep the immutable write fence independent of the
   execution cursor.
3. **Keep implementation details behind the interface.** A component's name
   identifies it for diagnostics. A consumer requiring an input method
   asks for its port. Use concrete component access only in the assembly
   that installed the implementation. Keep optional features explicit and
   reject a missing required contract before committing resources.
4. **Make ownership visible.** Decide which data belongs to a request, an
   execution ticket, a role, a session or the application. Pair tentative
   work with submission or rollback. Keep buffers pinned through completion
   or a proven fence. Apply the same rules to cancellation, retries,
   optional copy failures, role changes and cold rebuilds.
5. **Preserve the fast path.** Resolve descriptors and prepare immutable
   lookup tables outside the execution loop. Account for allocations,
   per-member scans, token copies, synchronization and new IPC traffic.
   Exercise the disabled path as well as the optimized path.

## Review and verification

- Trace one ordinary request and one using the new capability from the
  public entry point to a visible result. Identify who calls each new
  hook and what changes when the implementation returns a different result.
- Test a second configuration with a different shape or ownership model.
  Examples of meaningful variations include non-binary alignment, more
  state groups than fit inline, a different number of physical planes,
  a second provider of the same port and a component with no media input.
- Verify agreement across local and router admission, eager and deferred
  transfers, and initial and replacement sessions. Check failure before
  submission and after publication. A transport acknowledgement alone
  cannot prove that the destination activated the state.
- Run the [relevant tests](testing.md), the
  [isolated model-free build](building.md#build-without-a-bundled-model)
  and any affected [interop checks](implementing-an-engine.md#verify-interoperability).
  Record the external checkout and any skipped cases. Keep model-specific
  checks with the adapter that owns the bytes.
- Use [paired measurements](observability-benchmark.md) for host overhead.
  For device performance compare the same engine build, weights, hardware,
  TP, role topology, graph settings, prompt mix, cache temperature and
  concurrency. Report client latency and throughput separately from physical
  prefill and device timings. Check emitted tokens and cache correctness
  before interpreting a speed difference.
