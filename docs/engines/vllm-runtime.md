# vLLM Worker Runtime

Keel's vLLM backend lives in `engines/vllm/keel/` (with its test suite in
`engines/vllm/tests/`) and is installed into an upstream vLLM checkout as
`vllm/keel/` and `tests/keel/` using `engines/vllm/apply.sh`. See the
[vLLM engine integration guide](../../engines/vllm/README.md) for setup and
build steps.

This page documents the worker process model, engine registration API,
coordinator ring and control loop, generation progress contract, tensor-parallel
(TP) worker lifecycle, and runtime environment variables.

## Worker process model

A worker process connects a registered Python engine to a Keel node over a Unix
domain socket (UDS) control channel and shared-memory command/completion rings
defined by [Engine IPC](../protocols/engine-ipc.md). Launch a worker from the
patched vLLM environment with:

```sh
python -m vllm.keel --help
```

Key CLI options (`engines/vllm/keel/cli.py`):

| Option | Purpose |
| --- | --- |
| `--model-impl` | Registered engine name (`dummy`, `native_vllm`, `deepseek_v41`, or a custom registered engine). Defaults to `dummy`. |
| `--model-id` | Model identifier advertised in `Offer` (defaults to `deepseek-flash` for `deepseek_v41`). |
| `--model-path` | Local checkpoint directory (required for real model implementations). |
| `--uds` | Listen on a UDS path instead of adopting the inherited `KEEL_ENGINE_FD` descriptor. |
| `--tp` | Tensor-parallel worker count (default `1`). Engines with `RuntimePolicy.owns_tp=True` require `--tp 1` and configure parallelism through `--config-json`. |
| `--in-process-rank0` / `--no-in-process-rank0` | Fold rank 0 into the coordinator process when `--tp > 1` (default enabled; overridable with `KEEL_TP_IN_PROCESS_RANK0=0`) or spawn rank 0 as a separate worker subprocess. |
| `--layout` | Advertised KV pool layout (`layer_major` or `slot_major`). |
| `--no-draft` | Disable draft layers when supported by the model implementation. |
| `--enable-vision` | Enable the in-process vision tower and GPU media cache. |
| `--prefill-bf16-attn-proj` | Pre-dequantize attention projection FP8 weights to BF16 for Prefill cuBLAS GEMMs. |
| `--enable-cuda-graph` | Enable CUDA Graph capture and replay for Decode and speculative buckets. |
| `--dry-run` | Initialize configuration and workspace without loading checkpoint weights. |
| `--page-tokens`, `--vocab-size`, `--max-seqs`, `--max-batch-tokens`, `--slot-bytes`, `--available-kv-bytes` | Dimension and KV memory ceiling overrides. |
| `--config-json` | JSON object of engine options. Explicit CLI flags override JSON entries and model defaults. Worker arguments (`rank`, `tp_size`) cannot be set here. |

When adopting `KEEL_ENGINE_FD`, the CLI clears the descriptor's inheritable flag
before spawning TP worker subprocesses so only the coordinator owns the node
socket.

## Engine registration

Register custom engines with `register_engine` from `vllm.keel.models.registry`
by passing either a factory callable or an `EngineDescriptor`. Register the
adapter in both the coordinator and every worker process before engine creation.

```python
from vllm.keel.models.registry import EngineDescriptor, RuntimePolicy, register_engine
```

`EngineDescriptor` binds three pieces:

* `engine_factory`: callable constructing a `KeelModelEngine` given `rank`,
  `tp_size`, and model keyword arguments.
* `runtime`: a `RuntimePolicy` declaring whether the engine owns its TP group
  (`owns_tp`), runs headless non-zero distributed members (`headless_member` and
  `run_member`), enables rank-zero step tracing (`trace_rank_zero`), or opts
  into coordinated idle cyclic garbage collection after static heap freezing
  (`worker_gc`).
* `step_extensions`: local `StepExtension(descriptor, pipelined_safe=...)`
  contracts.

Declare `StepExtension(descriptor, pipelined_safe=True)` only when every
payload for that schema can overlap adjacent Prefill tickets under the slot
isolation rules and the engine retains ticket-specific resources until
retirement. Unknown, mismatched, or undeclared records serialize Prefill. These
declarations stay local to the coordinator and do not alter the wire descriptor.

Built-in registrations:

| Name | Execution model | Runtime policy |
| --- | --- | --- |
| `dummy` | CPU protocol and cache-arena test engine without model weights. | Default `RuntimePolicy()`. |
| `native_vllm` | Request-level `AsyncLLM` adapter (`VllmRequestAdapter`). | `owns_tp=True` with headless multi-node member support. |
| `deepseek_v41` | Step-level Hopper (`sm_90a`) engine (`DeepSeekV41KeelEngine`). | `trace_rank_zero=True`, `worker_gc=worker_gc_enabled`, and `pipelined_safe=True` for `vendor.deepseek_v41.engram`. |

## Coordinator, ring transport, and control loop

`EngineCoordinator` attaches one command/completion ring pair per control
connection. Event signaling uses Linux `eventfd` descriptors:

* The coordinator signals the completion eventfd whenever it publishes new
  results or frees command ring space.
* The node signals the command eventfd for new submissions or freed completion
  space. Both waits start armed.

Backpressure and fairness rules:

* A full completion ring halts new command intake. The coordinator finishes the
  group already dequeued, preserves results in order, and services the control
  channel between groups. Control is checked at bounded intervals even under
  sustained pipeline traffic.
* The coordinator gives the command ring a turn between control frames so
  repeated health probes cannot starve step submissions.
* During draining shutdown (`shutdown(drain=True)`), the node must continue
  reading completions while awaiting `shutdown_ack`. The coordinator cancels
  unfinished requests, drains terminal events without requiring extra credit,
  and completes engine teardown before sending `shutdown_ack`. Engine teardown
  isolates host cleanups while preserving the first exception, releasing
  GPU-backed storage, CUDA-registered grammar arenas, pinned mask rings, and
  mHC/IPC handles only after `retire()` succeeds (issuing host-only
  `arena.abort()` if `retire()` fails). For native request streams, the reader
  finishes closing before publishing `RequestEnd`.
* Empty and ops-only step tickets retire on ticket-scoped CUDA events rather
  than falling back to device-wide `retire()`. `EngineCoordinator` routes
  disjoint `ReleaseOp`/`MapPagesOp` ops-only tickets behind in-flight Prefill
  steps while preserving FIFO ACK order.
* Nonblocking `vendor.deepseek_v41.media` auxiliary encodes run on a dedicated
  Vision CUDA stream via two-phase `start_prepare_batch` /
  `finish_prepare_batch` tracked in coordinator pending aux state
  (`_pending_tp_aux` / `_async_aux`). Explicit auxiliary dependencies and
  same-key in-flight media tasks drain across both async and sync paths before
  dependent execution or artifact reuse.
* The Python control multiplexer rejects duplicate replies. On fatal errors it
  closes any file descriptors buffered in unread replies and refuses further
  requests. Callers own the socket and must close both the mux and the socket
  at teardown.
* Every step returns one result per original member in submission order,
  including faults and skipped members. Media and constraint auxiliary failures
  report per-item `AuxDone` statuses. Attachment handlers own received file
  descriptors even on failure.
* Auxiliary task dependencies must reference earlier tickets. When
  `independent_execution` is negotiated, a newer ready auxiliary task may bypass
  the oldest pending task at most once; the next auxiliary dispatch serves the
  oldest ticket.

## Generation progress and slot acquisition

Keel tracks the next KV write position separately from the accepted output token
count. For a request with prompt length `P` and `g` retained generated tokens:

* When `g > 0`, the committed cursor equals `P + g - 1` and the last retained
  token is the pending input to the next step. All `g` tokens count toward
  `max_new_tokens`.
* When `g == 0`, the cursor lies within the prompt (`<= P`). A P-to-D handoff at
  the prompt boundary retains one sampled pending token at cursor `P`.
* A `GenerationSpec` arrives in `Acquire`; a `Restore` carries `prompt_len`,
  committed cursor, protected extent, generated count, original budget, RNG
  state, pending token, and retained history. Any negotiated `std.gen_state`
  record must agree with this cut.

On retry or truncation, the engine restores generated-token penalties, reasoning
boundaries, and grammar progress before sampling again, clears speculative
drafts, and uses the supplied RNG stream. Truncation can reset private attention
state (such as sliding-window validity and pending compressor rows), so a retry
does not guarantee identical logits to an uninterrupted full replay.

### Slow slot acquisition and filter caching

Each interpreter caches up to 64 immutable, bias-free `std.token_filter` sets of
at most 4,096 token IDs, keyed by the encoded filter payload and vocabulary
size. Every lookup validates the negotiated capability and framing. Mutable
biases, grammar cursors, sampling state, and request histories remain private to
each slot.

Diagnostics automatically log slow slot operations without emitting request
prompts, schemas, token IDs, or text:

* **Slot build (`>= 100 ms`)**: logs process ID, slot, stream, restore flag,
  wall times for policy validation, state construction, manager lookup, and
  constraint binding, plus calling-thread CPU time.
* **Slot operation batch (`>= 100 ms`)**: logs ticket, operation count, and wall
  time in microseconds (including any work flushed by that operation batch).
* **Grammar compilation (`>= 100 ms`)**: logs executor queue time, compile time,
  and compiler-thread CPU time.

## Tensor-parallel worker lifecycle

For `--tp > 1`, `TpEngineProxy` coordinates ranks over ordered per-rank UDS
control channels and, by default (`KEEL_TP_SHM=1`), a two-lane single-writer
multi-reader (SWMR) shared-memory transport for step submission and reply
collection.

* **SWMR lanes and decoding**: Each worker decodes the exact sequence number
  acquired from the lane header. The native helper
  `tp_shm_decode_req(base, length, seq)` also decodes the latest publication
  when `seq` is omitted. The coordinator retains a lane until every reader has
  acknowledged it.
* **Peer attestation and deferred confirmation**: Rank 0 supplies the full
  encoded reply while follower ranks attest to identical bytes with SHA-256
  digests (or full reply comparisons on the UDS-only path). By default the
  coordinator waits for peer confirmation before delivering step results.
  Setting `KEEL_TP_SWMR_DEFERRED_CONFIRM=1` allows early delivery of ordinary
  nonterminal results while a successor step is in flight; terminal completions,
  write receipts, and faults (including `Restore` receipts) still wait for the
  local fence and all peer acknowledgements. Leave deferred confirmation off
  when partial-stream failure visibility matters.
* **Digest checks and idle deadlines**: With `KEEL_TP_VERIFY_DIGEST=1`, every
  submission synchronously verifies peer digests even when rank 0 retires no
  receipts, catching peers that retire an extra ticket. An idle poll drains a
  remote rank 0 so the final ticket completes without another submission. All
  idle polls of a deferred peer confirmation share a single RPC deadline; expiry
  aborts the transport even if the worker process is still alive with a pending
  GPU event.
* **POSIX shared memory cleanup**: Shared arenas (`SharedGrammarArena`,
  `SharedVerifyGrammarArena`) and TP broadcast rings unlink their POSIX shared
  memory names once all readers have attached and completed the handshake. Open
  mappings remain valid until close; replacing a failed rank requires starting a
  fresh TP group.
* **Offer merging for host Verify width**: When merging Step execution offers
  across TP ranks (`merge_offers` in `engines/vllm/keel/runtime/tp_worker.py`),
  each rank resolves `max_host_verify_width` locally (defaulting to its
  `speculation.split_draft_verify.max_width`), intersects split and host limits
  independently by minimum, and omits `max_host_verify_width` from the merged
  offer when both minima coincide.
* **Failure fencing and shutdown**: A rendezvous failure, framing error,
  transport timeout, execution exception after batch publication, or rank
  disagreement (including an in-process rank 0) closes all TP channels and
  retires the group permanently. No subsequent batch can overwrite the shared
  request slot, and a worker that cannot attach a negotiated shared channel
  exits immediately so the coordinator detects rank loss. During teardown, local
  ranks share a 5-second graceful exit deadline after control channels close,
  followed by `SIGKILL` and up to 2 additional seconds of wait; a timeout during
  driver teardown propagates after local shared-memory and rendezvous cleanup.
  The owning node must still fence the process group before reusing shared memory.

### Structured failure diagnostics

`engines/vllm/keel/runtime/diagnostics.py` emits single-line, strictly
request-free JSON diagnostics to `stderr` on fatal engine, TP, CUDA Graph, and
CLI errors (`engine.step_failure`, `engine.tp_submit_failure`,
`engine.tp_confirm_failure`, `engine.tp_worker_step_failure`,
`engine.tp_worker_control_failure`, `engine.cuda_graph_failed`, and
`engine.cli_fatal`):

* Payloads include only whitelisted runtime metadata: `pid`, `exc_type`,
  `rank`, `tp_size`, `ticket`, `active_ticket`, `mode`, `bucket_rows`,
  `graph_family`, verified `CudaGraphError` (`cuda_api`, `cuda_code`),
  `was_offloaded`, `exec_resident`, safe CUDA memory samples (`free_bytes`,
  `total_bytes`, `torch_allocated_bytes`, `torch_reserved_bytes`, falling back
  to the last cached sample if querying CUDA fails), `vmm_tag_stats`,
  `captured_graphs`, `instantiated_graphs`, sanitized `[filename, lineno,
  funcname]` stack frames without locals or source text, and any secondary
  `cleanup_errors` attached without masking the primary exception.
* Cross-process TP worker errors return bounded request-free summaries
  (`safe_error_summary`) rather than raw exception strings.
* Delayed Vision completion, cancellation, and TP proxy auxiliary failures
  attribute `ticket` / `active_ticket` to the originating media ticket.

## Distributed execution members

For multi-node request-level serving with `--model-impl native_vllm`, launch one
foreground process per assigned host with `--tp 1`. Pass identical tensor and
pipeline dimensions, `nnodes`, `master_addr`, `master_port`, and
`distributed_executor_backend = "mp"` in `native_args` inside `--config-json`,
assigning each host a unique `node_rank` starting at `0`:

* Only `node_rank = 0` accepts Keel IPC; other hosts run as headless members
  executing the MP worker monitor inline. Exiting any member retires the
  assignment.
* Without an external block observation feed, `native_vllm` partitions its cache
  by deployment namespace and request tenant (with an empty tenant forming a
  distinct partition). Enabling a block observation feed requires a single
  matching scope. Native scheduling owns its KV layout and grants no external
  transfer rights.
* On IPC loss, the request adapter drops undeliverable output and allows up to
  5 seconds for stream cancellation before cancelling outstanding tasks and
  reporting failed teardown. A failed shutdown is never treated as proof that
  shared state is safe to reuse.

Across multi-stage Step offers, all stages must agree on the schema for every
state kind. A stage that does not own a kind reports an empty rank list for it,
while every merged kind must have at least one owner and all stages contribute
memory inventory and preparation receipts. Binding checks verify every layout
field including defaults when a peer omits a sharding declaration; missing
declarations cannot satisfy named, replicated, or grouped layouts, and strided
parts must stay disjoint across slots.

## Coordinated worker idle GC

After model preparation, workers with `RuntimePolicy.worker_gc` enabled freeze
the static Python heap once (unfreezing at shutdown) so request-scoped objects
remain collectible without scanning static weights and graph metadata.

`WorkerGC` (`engines/vllm/keel/runtime/worker_gc.py`) disables automatic cyclic
GC and runs collections at coordinated boundaries:

* Checks allocation pressure (`young >= 250,000` or `middle >= 60`) in idle gaps
  and schedules a full collection boundary every 30 seconds (extending to 60
  seconds when a full pass frees nothing, with a 300-second busy ceiling).
* Before a full collection boundary, the coordinator drains outstanding steps
  and ensures every TP rank has retired its GPU work and mask publications. A
  busy rank defers the check by 1 second.
* After 60 seconds without a full collection, CPU-only grammar compilation and
  cursor preparation may proceed concurrently during collection.
* Set `KEEL_WORKER_GC_IDLE=0` (global override across all participating workers)
  or `KEEL_DEEPSEEK_V41_IDLE_GC=0` (DeepSeek-V4.1 default) to disable idle GC
  management and retain Python's automatic GC policy.

## Runtime environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `KEEL_WORKER_GC_IDLE` | `1` | Global switch for coordinated worker idle GC; overrides adapter defaults. |
| `KEEL_DEEPSEEK_V41_IDLE_GC` | `1` | DeepSeek-V4.1 default for idle GC when `KEEL_WORKER_GC_IDLE` is unset. |
| `KEEL_LAZY_GRAPH_RELOAD` | `1` | Defer CUDA Graph executable instantiation/upload during elastic role transitions until first use. Overrides adapter defaults. |
| `KEEL_TP_IN_PROCESS_RANK0` | `1` | Run TP rank 0 inside the coordinator process when `--tp > 1`. Set `0` to spawn a separate rank-0 subprocess. |
| `KEEL_TP_SHM` | `1` | Enable two-lane SWMR shared-memory TP step transport. Set `0` for UDS-only transport. |
| `KEEL_TP_SWMR_DEFERRED_CONFIRM` | `0` | Allow early return of nonterminal TP step results while a successor step is in flight. |
| `KEEL_TP_VERIFY_DIGEST` | `0` | Synchronously cross-check SHA-256 step-done digests across TP peers on every submission. |
| `KEEL_TP_SHM_REQ_CAP`, `KEEL_TP_SHM_REP_CAP`, `KEEL_TP_SHM_SPIN_US` | Runtime defaults | Request/reply SWMR ring capacities and spin duration in microseconds. |
| `KEEL_PIPELINE_DEPTH` | `2` | Maximum pipelined in-flight step depth in the coordinator. |
| `KEEL_COORDINATOR_SPIN_US`, `KEEL_COORDINATOR_BLOCKING_EVENT_WAIT` | Spin enabled (`blocking=0`) | Coordinator event-loop busy-spin duration and blocking eventfd wait toggle. |
| `KEEL_RANK_CPUSETS` | Unset | Per-rank CPU affinity pinning for TP worker processes. |
| `KEEL_STEP_BUBBLE_TRACE_DIR` | Unset | Directory for rank-zero JSONL step timing traces. Replay timing uses asynchronous CUDA events (`gpu_replay_us` is `null` if unavailable); host submission and predecessor retirement overlap GPU work and are not additive. |

## Testing

The engine test suite resides in `engines/vllm/tests/` and is installed at
`tests/keel/` in a patched vLLM checkout:

* `tests/keel/ipc/`: wire codecs (`test_codec.py`, `test_wire.py`), shared
  memory rings (`test_shm_ring.py`), CUDA VMM bindings (`test_cuda_vmm.py`),
  and pipeline tests (`test_pipeline.py`).
* `tests/keel/runtime/`: coordinator, dummy TP agreement, handoff, elastic
  moves, VMM offload, and request adapter tests (`test_coordinator.py`,
  `test_control_plane.py`, `test_handoff.py`, `test_kv_extent.py`,
  `test_vmm_offload.py`, `test_request_adapter.py`, `elastic/`).
* `tests/keel/constraints/`: grammar, JSON, DSML tool plan, shared arena, and
  speculative verification tests.
* `tests/keel/models/deepseek_v41/` and `tests/keel/kernels/deepseek_v41/`:
  CPU assembly dry runs (`test_assembly.py`), frontier contract checks, graph
  policy tests, and Hopper (`sm_90a`) kernel parity suites.
* `tests/keel/interop/`: cross-language Rust/Python wire and frontier header
  compatibility tests.

## Related documentation

* [vLLM Cache Arenas, Handoff, and Elastic Residency](vllm-cache-and-handoff.md)
* [DeepSeek-V4.1 Hopper Engine](deepseek-v41-engine.md)
* [DeepSeek-V4.1 Structured Decoding](deepseek-v41-constraints.md)
* [Engine IPC](../protocols/engine-ipc.md)
* [Engine Extensions](../protocols/engine-extensions.md)
* [vLLM Engine Integration README](../../engines/vllm/README.md)
