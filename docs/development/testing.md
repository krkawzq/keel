# Test Keel

Choose a test by the boundary the change crosses. Use the workspace root and
the same Cargo profile for helper binaries and tests.

## Distributed and heterogeneous checks

Build `keel-engine-mock` in the same profile as the tests and point
`KEEL_ENGINE_MOCK_BIN` at the binary. The `native_vllm` example's Python test
uses the in-tree `python/` SDK and requires Python 3.11+ as `python` on `PATH`
(override with `KEEL_SDK_PYTHON`). Set `KEEL_VLLM_REPO` and `KEEL_VLLM_PYTHON`
for the `python_e2e` and `serving_e2e` Python tests. Run the following
checks on a Linux CPU test host.

```sh
cargo test --locked -p keel-router --test control_plane --test domains
cargo test --locked -p keel-engine --test catalog --test transfer
cargo test --locked -p keel-models --test serving_e2e -- distributed_step_group heterogeneous_hybrid_tiers
cargo test --locked -p keel-models --no-default-features --example native_vllm
scripts/check-concurrency.sh stress 3
```

The distributed serving test launches two node agents and a headless
member over loopback. It verifies publication, concurrent generation,
restart and retirement. The heterogeneous test exercises distinct cache
domains on a single node. The native IPC fixture substitutes the model
executor. Actual collectives, cross-host transport, GPU memory pressure
and model equivalence require separate hardware tests.

## CPU checks

File transport and KV tiering tests require a filesystem with direct I/O.
When the Cargo target is on tmpfs, set `KEEL_TEST_DIR` to a writable
directory that supports `O_DIRECT` before running the workspace suite.

```sh
cargo test --locked -p keel-engine-protocol
cargo test --locked -p keel-scheduling -p keel-sim --all-targets
cargo test --locked -p keel-sim --no-default-features --lib
cargo test --locked -p keel-models --test serving_e2e \
  deepseek_v41_full_http_to_sse_pd_stack_with_mock_engines
```

To exercise [local lifecycle hooks](../reference/hooks.md) and anonymous
storage, select a local filesystem that supports both `O_TMPFILE` and
`O_DIRECT` for `KEEL_TEST_DIR`. The process tests run a mock master and
worker, restart a workload, check the worker report, then wait for either
SIGTERM or an administrative shutdown. The file tests also kill an isolated
child that owns an anonymous region.

```sh
cargo test --locked -p keel-serving --lib hooks::
cargo test --locked -p keel-models --test serving_e2e managed_hooks
cargo test --locked -p keel-transport --test file
```

The [serving integration test](../../crates/keel-models/tests/serving_e2e.rs)
creates synthetic checkpoint assets and drives an HTTP request through
preprocessing, prefill, handoff, and decode. It checks streaming output
without requiring a model server.

To exercise the same mock P/D stack through the transport on a CPU machine,
use the explicit [RDMA simulator](rdma.md#cpu-checks). The test checks for
nonzero network payload bytes. The agent lifecycle test checks that a
managed agent can release its transport and reopen the advertised address.

| Change | Start with |
| --- | --- |
| Request or tool conversion | [Protocol tests](../../crates/keel-protocol/tests) and [rendering tests](../../crates/keel-models/tests/render.rs) |
| Cache ownership | [Directory model](../../crates/keel-pages/tests/model.rs), [two-phase operations](../../crates/keel-pages/tests/two_phase.rs), [scoped ranges](../../crates/keel-pages/tests/index.rs), [history restart](../../crates/keel-pages/tests/index_snapshot.rs) and [physical inventory](../../crates/keel-pages/tests/directory_snapshot.rs) |
| Control delivery | [Link semantics](../../crates/keel-link/tests/semantics.rs), [failure cases](../../crates/keel-link/tests/faults.rs), and [migration](../../crates/keel-link/tests/migration.rs) |
| Resource policies | [Routing tests](../../crates/keel-models/tests/routing.rs) and [virtual workloads](../concepts/quality-of-service.md) |
| IPC codecs | [Rust protocol](../../crates/keel-engine-protocol/src/), [C layout](../../crates/keel-engine-protocol/include/keel_engine_ipc.h), and the backend decoder |

CPU mock ranks leave NUMA placement unspecified so host allocations work
on systems without memory policy support. Explicit placement still requires
the kernel to support NUMA binding.

Some tests spawn `keel-engine-mock` by path. Build it first. If you override
Cargo's output directory, use that directory for the executable too.

```sh
cargo build --locked -p keel-engine-mock
export KEEL_ENGINE_MOCK_BIN="$(pwd)/target/debug/keel-engine-mock"
cargo test --locked -p keel-engine
```

## Sizing the worker pool

Use [cpu_pool](../../crates/keel-models/examples/cpu_pool.rs) on a quiet
Linux host with two-way SMT. Supply a tokenizer directory. The example
loads no model weights. Compare the same CPU mask and release build.

```sh
export KEEL_DEEPSEEK_V41_MODEL=/models/checkpoint
cargo run --locked --release -p keel-models --example cpu_pool -- \
  --threads 16,24,32 --cpus 48 --compilers 4 --rounds 3
cargo run --locked --release -p keel-models --example cpu_pool -- \
  --threads 8 --cpus 16 --compilers 2 --rounds 3
```

Each round rotates the order. Every case warms an independent serving
pool and completes the same 4,096 jobs with at most 96 outstanding. Use
`--requests` and `--inflight` to change the workload. Per 16 jobs, 13
tokenize synthetic prompts, one resizes a BMP and two compile and check
local JSON schemas. Independent compiler threads acquire external CPU
permits. They model concurrent host work. Actual subprocess startup,
XGrammar, IPC, the network and GPU execution require separate tests.

Read one JSON object per case. Compare `jobs_s`, `tokens_s` and the process
CPU seconds per wall second (`cpu_cores`) alongside p99 and maximum waits
in microseconds. Compilation waits include the compiler queue and permit
acquisition. The stream lane receives a detokenization probe every 1 ms.
`stream_wait_us` starts at submission. `stream_due_to_done_us` also includes
producer scheduling delay and probe execution. Check that token counts
match before comparing medians. Repeat with lower concurrency to expose
utilization and latency tradeoffs below saturation.

## Observability

Build the engine mock as above. Run `cargo test --locked -p keel-observability
-p keel-telemetry -p keel-history -p keel-gateway` to exercise the recorder,
Link acknowledgments, storage pressure, HTTP termination and admin reads.
Setting `KEEL_TEST_CLICKHOUSE` does not affect that command because the
`keel-history` ClickHouse test is `#[ignore]`. Set `KEEL_TEST_CLICKHOUSE` to
a private, isolated test server URL when running `custom_tools_e2e` below
(which also correlates remote preprocessing with the gateway and router on the
master's live endpoint) to exercise the historical endpoint, or run
`cargo test --locked -p keel-history -- --include-ignored` to check the
ClickHouse adapter. Each integration creates a uniquely named table with TTL.
Use a disposable database.
Browser and bundle checks are documented in
[monitoring](../operations/monitoring.md). Measure end-to-end overhead
with the [SSE benchmark](observability-benchmark.md).

For a host-only check of [striped push](../architecture/kv-cache.md#striped-push),
run `cargo test --locked -p keel-node --test node_e2e tp4_bound_push_stripes_full_pages_before_decode_activation`.
`MockConfig::replicated_pages` defaults to false. Enabling it declares
replicated fixed KV pages and writes identical signatures on every rank.
CPU mock ranks leave NUMA placement unspecified so the host tests can run
in containers without `mbind`.
The test counts loopback payload bytes and compares destination pages
after a real router and two node masters complete a mock request. It
does not measure physical RDMA rails, GPU peer bandwidth or latency.

## Deterministic mock output

Set `MockConfig::scripted_tokens` to a nonempty vector of vocabulary IDs
and disable `support_spec`. Each slot reads the same sequence from its own
accepted token count, including after a handoff or retry. EOS, stop IDs
and the request budget can end it early. Reaching the last token otherwise
reports a length limit. Omit the script for hash-based sampling.

```sh
cargo test --locked -p keel-models --no-default-features --test custom_tools_e2e
cargo test --locked -p keel-stream
```

The [custom integration test](../../crates/keel-models/tests/custom_tools_e2e.rs)
uses loopback HTTP, a P/D pair and a managed worker. It checks streaming tool
calls, validation and live generation changes. The generic stream suite uses
a synthetic parser. Bundled model suites use `KEEL_DEEPSEEK_V41_MODEL` for checkpoint tokenization
when configured. The ignored tests `single_core_throughput` and
`single_core_paced` in `crates/keel-models/tests/stream_deepseek_v41.rs`
require both `KEEL_DEEPSEEK_V41_MODEL` and `STREAM_CPUS` (one CPU index, e.g.
`STREAM_CPUS=3 cargo test --locked -p keel-models --test stream_deepseek_v41 -- --ignored single_core_`).

## Concurrency checks

Run the [concurrency driver](../../scripts/check-concurrency.sh) on a Linux
build host. Set `KEEL_TEST_DIR` to a scratch directory supporting direct I/O.
Use a toolchain with ThreadSanitizer and the Rust standard library sources
for the instrumented pass.

```sh
RUST_TEST_THREADS=8 scripts/check-concurrency.sh stress 6
RUSTUP_TOOLCHAIN=nightly scripts/check-concurrency.sh tsan
```

The stress pass selects lifecycle, wakeup, cancellation, admission,
reconnection, mixed scheduling, connector cancellation, seal ordering,
private handoff copies, frontier move fences and pressure tests by name. Set both Python variables
described below to include the 4 KiB completion ring shutdown test.
It sends 300 operations-only tickets to a Python subprocess and checks
their order through budgeted polls after shutdown. The wire test
(`full_session_lifecycle_and_bidirectional_ring_backpressure` in
`keel-engine-protocol`, matched by the `pressure` filter and also run by
`cargo test --locked -p keel-engine-protocol`) gates each reader on its writer
reaching `Full` and checks actual space wakeups.
The mock releases held replies on a draining shutdown and honors their
due times. Immediate shutdown can discard pending results.

The sanitizer pass rebuilds the standard library and runs workspace
library and integration tests, excluding five timing checks and the full
Python HTTP dry run. Run timing checks separately on the normal build.
Leave `KEEL_ENGINE_MOCK_BIN` unset to build a matching mock, including the
instrumented child in sanitizer mode. Set `KEEL_TEST_TIMEOUT` to change the
600-second watchdog per pass after compilation.

ThreadSanitizer tracks memory within a process. Use the child-process
ring tests to check eventfd wakeups and progress with full queues.
These checks cannot establish device ordering or cross-host correctness.

## Pooled constraint checks

Run `cargo test --locked -p keel-constraints --all-features` for process,
overload, lease and local transport tests. With `KEEL_VLLM_REPO`,
`KEEL_VLLM_PYTHON` and `KEEL_DEEPSEEK_V41_MODEL` set, run the real tokenizer
and compiled-program test on a CPU host.

```sh
cargo test --locked -p keel-constraints --features pool real_program -- --ignored
```

On Linux, set `KEEL_VLLM_PYTHON` to the serving interpreter with the
compiler module installed and `KEEL_DEEPSEEK_V41_MODEL` to the local
checkpoint. The following test uses the isolated Python command from the
serving configuration and reads supervisor and helper masks from procfs.
It needs Bash and at least four allowed logical CPUs. Allow 49 for the full
48-CPU compute mask plus one control CPU.

```sh
CUDA_VISIBLE_DEVICES='' cargo test --locked -p keel-models --test compiler_affinity -- --ignored --nocapture
```

The test checks single-slot progress, reuse before publication, cancellation
during a simulated compiler stall, stream progress, real helper recovery and
routing between a measured worker and a synthetic idle peer. It also submits
32 identical requests with 24 Rust workers and four helpers. The transport
is local and no engine runs.

For two test hosts with a working network Fabric, run the following command
on each host. Set `KEEL_EXCHANGE_LISTEN` to a private source IP and unused
port on the publisher. Set `KEEL_EXCHANGE_PEER` to the same address on the
consumer. Start the publisher first. The test checks a synthetic 10 MiB
frame on the data path.

```sh
cargo test --locked -p keel-constraints --features pool distribution::tests::fabric_exchange -- --ignored --nocapture
```

## Cross-process and hardware checks

Follow [engine interoperability](implementing-an-engine.md#verify-interoperability)
to exercise a Python dry run. Set both `KEEL_VLLM_REPO` and
`KEEL_VLLM_PYTHON`. The Python tests skip when both are absent and fail for
partial or invalid configuration. Use `-- --nocapture` to inspect skips. For
the [model engine tests](../../crates/keel-models/tests/), verify which model
implementation and execution mode each test actually selected.

A CPU pass checks the paths exercised by its fixtures. For GPU changes record
the device, driver, backend build, TP layout, data types, and exact shapes.
Compare outputs on the target engine. Use actual peers to test cross-host
transfers, including delayed completions and failures. Keep functional results
separate from [performance measurements](benchmarking.md).

## Rendering fixtures

Set the model-path environment variable expected by `keel-models` to the
checkpoint when running
`cargo test -p keel-models --test render synthetic_render_and_token_ids`.
Compare the synthetic requests under [`tests/data/`](../../tests/data/) with
their expected results. For new fixtures, generate expectations with the
reference rendering environment.
Include unusual JSON numbers, duplicate keys, namespace collisions, deferred
tools, and control-token spellings inside call IDs. Check literal ranges,
image order, and token IDs as well as prompt text.

An optional external golden fixture can be selected with `KEEL_GOLDEN_PRIVATE`
pointing to its manifest directory. Keep fixture samples out of the repository
and report only aggregate results and mismatch positions.

## Engine integration

Use a target directory on the build worker. Put `KEEL_TEST_DIR` on a
filesystem with direct I/O. Build the standalone mock in the same target
and set the Python paths before running the [driver checks](implementing-an-engine.md#verify-interoperability).

```sh
cargo test -p keel-node --test node_e2e mixed_cluster_native_and_managed_generation
cargo test -p keel-node --test node_e2e aligned_and_partial_cuts_match_uninterrupted_and_local_replay
cargo test -p keel-node --test node_e2e connector_failures_settle_service_once_and_fence_ambiguous_activation
cargo test -p keel-scheduling placement
cargo test -p keel-engine-mock --lib multi_rank_snapshot
cargo test -p keel-node --test node_e2e -- elastic::tp4_mixed recall::
```

The mixed test runs separate Private, Leased and Managed processes. The
connector transports a synthetic state signature. A successful result
covers permit ownership, token delivery and control receipts. Check
checkpoint numerics, GPU ordering, memory peaks, graph coverage and
cross-host transfer separately on the deployment.

The TP4 tests run four logical CPU ranks per mock session and separately
attached KV planes. They exercise direct Prefill and Decode moves and a
parked import that must retry after a rejection. The multi-rank mock
checks a digest of all transferred planes, including the partial page,
before publishing the imported slot. Its private checkpoint never supplies
the missing KV bytes. The HTTP response must match the uninterrupted tool
stream, including usage and the final frame. The recall test holds the
last producer step while the reserved decoder returns to Prefill, then
checks that a sibling decoder completes the request exactly once.
These tests use local Link and CPU fabrics. They do not run GPU collectives,
a model-specific grammar compiler or production device kernels.
