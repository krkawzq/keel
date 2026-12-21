# Serving workload scenarios

The [Go runner](../../scripts/observability/soak/) drives an isolated Chat
gateway over IPv4 loopback. It uses Go 1.22+ and the standard library.
Specify a test port. The client never follows redirects, honors proxies,
opens control connections, submits customer traffic or manages processes.
It writes only aggregate JSONL to standard output. Standard error reports
phase names, ordinals and Unix millisecond start times for coordinating
a separate fault injector. Run only against a disposable test service.

## Validate the client and a CPU mock

From the repository root, run the following in a test environment.

```sh
(cd scripts/observability && go test -race ./soak)
KEEL_CUDA_NO_KERNELS=1 cargo build --locked -p keel-models \
  --no-default-features --example custom_text
"${CARGO_TARGET_DIR:-target}/debug/examples/custom_text" all-in-one \
  --mock --bind 127.0.0.1:28190 --worker-threads 3
```

When the worker is ready, use a second terminal.

```sh
cd scripts/observability
go run ./soak -port 28190 -n 32 -concurrency 8 -tokens 32 \
  -phases plain,long,disconnect,prefill,fanout,slow -read-delay 1ms
```

The mock uses byte tokens. Keep the prefix within its 4,096-token
context. It tests the client, gateway, P/D handoff and cancellation
paths. To exercise declaration rejection, build the `custom_tools` example
with the same flags and launch its `all-in-one --mock` server on a separate
loopback port. Run `go run ./soak -port 28192 -model custom-tools -n 24
-phases plain,limits` from the client directory. A text-only deployment
rejects those requests before schema validation and would fail this gate.
Use a model with real constraint support for generation under a grammar.

## Run a controlled hardware test

Set the port, model and tier for your private gateway. Start with a
small wave. Keep `-allow-shed` at zero until the ordinary path is stable.

```sh
cd scripts/observability
go build -o /tmp/keel-soak ./soak
/tmp/keel-soak -port 28191 -model pool-test -tier standard \
  -phases plain,hot,object,tool,invalid,mixed -n 16 -concurrency 4
/tmp/keel-soak -port 28191 -model pool-test -tier standard -seed 73 \
  -phases cold,tool_cold,churn -probe-cold -recovery 30s \
  -n 128 -rounds 4 -concurrency 16 -burst 16 -interval 2s -allow-shed 16
/tmp/keel-soak -port 28191 -model pool-test -tier standard \
  -phases switch -n 64 -rounds 3 -concurrency 8 -prefix 4096 \
  -tokens 2048 -timeout 3m -read-delay 15ms -recovery 30s -probe-cold
```

Each phase issues `-n` requests through a fixed number of clients.
Repeating the schedule increments the phase ordinal. Change `-seed`
between runs to avoid revisiting generated cold keys. Concurrency limits
apply even if paced bursts fall behind. A slow service can delay the next
burst. Check actual throughput and peak concurrency in the output.

| Phase | What the client sends or checks |
| --- | --- |
| plain | Unconstrained request with visible output |
| hot, cold | Shared or per-request strict JSON Schema with one allowed string |
| object | JSON object response with a specific synthetic value |
| tool, tool_cold | One forced function with fixed or per-request arguments, including fragmented tool calls |
| invalid | 1,025 function declarations, expecting the specific HTTP 400 tool count error across any runtime `max_tools` setting |
| limits | Exceed tool count, enum size, local reference cycle, reference expansion, byte and depth limits in sequence. Each request requires the corresponding HTTP 400 reason. |
| isolation | Interleave invalid schemas with ordinary, structured and tool requests |
| long | Count upwards until the requested output budget or model stop |
| prefill, fanout | Long input with a unique or shared prefix, respectively |
| disconnect | Cancel a live stream after one to four visible events chosen by the seed and request ordinal |
| slow | Delay between SSE events to simulate a slow reader |
| mixed | Eight-request cycle including ordinary, constrained, over-budget and cancelled traffic |
| churn | Interleave frequently reused schemas and new schemas with ordinary probes |
| switch | Combine prefill pressure, long generation, constraints, cancellation and slow readers |

Long, cancelled and slow requests always stream. The other requests
alternate streaming and buffered mode after each cycle. Use at least
16 requests to exercise both modes of an eight-request cycle.

## Reproduce failure windows

1. Run an unchanged control and record the model, binaries, P/D membership,
   compiler settings, topology, seeds, queue limits and competing traffic.
2. During `switch`, use a separate test controller to borrow one replica once
   requests have reached Prefill or Decode. Keep a compatible destination
   available. Repeat in the other direction. Correlate the runner timestamps
   with transfer, activation, role change and completion evidence.
3. During `churn`, inject compiler loss in the isolated environment. Check
   ordinary and cached requests separately from new keys. Compare queue
   pressure with `constraint.program` events. A nonzero exit is expected
   when a compiler outage surfaces to a measured request.
4. Compare accounting and active resources after the final probe with
   their initial values. Check that cancelled streams release all slots
   and that every logical job is billed once. The client checks only
   client-visible usage. Server-side records are required to prove
   migration actually happened or that no resource leaked.

## Interpret the output

Each row gives per-kind and combined outcomes and HTTP status counts.
HTTP 0 denotes a missing response. `success_fraction` excludes intentional
disconnects and expected rejections. `ok_qps` counts validated completions.
`TTFTms` starts at HTTP submission and ends at the first visible text or
tool delta of a successful stream. `TotalMs` includes the body through EOF.
`MaxGapMs` reports the largest gap per successful stream with at least two
visible events. Gaps include intentional reader delays. Distributions are
nearest-rank p50, p95, p99 and maximum over successful requests.

A phase requires a stable response ID per request, a single finish, exact
usage arithmetic, completion within the output budget and one final
`[DONE]` for streams. Strict and tool outputs must match the expected
object, with no duplicate key. After each phase the runner checks
ordinary generation and, with `-probe-cold`, a fresh schema. Each probe
can retry for `-recovery`. Failed recovery stops subsequent phases.

Exit 1 indicates a failed phase, including timeouts, malformed replies,
missing recovery or excess shedding. HTTP 429 and explicit HTTP 503
`constraint_pool_full` can count toward `-allow-shed` on generation requests.
Intentional rejections and disconnects must meet their own expectations. Use
`-ttft-p99 2s` to enforce a stream latency budget. Set `-gap-p99`
to bound inter-event stalls and `-min-long` to require a measured
minimum output length on long requests. A maximum token budget alone
cannot force a model to reach that length. Exit 2 indicates
invalid flags or an output failure. Limits include 256 concurrent
clients, 100,000 requests per phase and 16 MiB per response, with the
product of response limit and concurrency capped at 256 MiB. Account
separately for decoded objects, request buffers and percentile samples.

## Exercise planned master handoff

Run the [handoff suite](../../crates/keel-models/tests/serving_e2e/master_migration.rs)
on a dedicated Linux test worker. Use temporary empty directories and
dynamic ports. Keep production endpoints, credentials and handoff variables
out of the test environment. These scenarios use actual Rust server processes,
local TCP, a temporary authority file and mock engines.

```sh
export KEEL_CUDA_NO_KERNELS=1
cargo build --locked -p keel-engine-mock
export KEEL_ENGINE_MOCK_BIN="${CARGO_TARGET_DIR:-target}/debug/keel-engine-mock"
cargo test --locked -p keel-models --test serving_e2e master_migration:: -- --test-threads=1 --nocapture
cargo test --locked -p keel-models --test serving_e2e master_migration::scale:: -- --ignored --test-threads=1 --nocapture
```

Each mock replica reserves at least 64 every-page slots and scales this
pool to 24 slots per configured sequence for prompt and decode grants.
The ten-worker fixture checks a split topology with five producers,
five fast decoders and ten standard decoders. By default this layout is
idle. On a host with a working RDMA device, set `KEEL_TEST_HANDOFF_NIC` to
its name for the second test command above. This enables real cross-process
host transfers with mock engines, 420 simultaneous streams and independent
TCP control endpoints. Use a release build and allow enough threads and
file descriptors. Each source stream requests 7,680 mock tokens. The test
checks the sealed request count and at least 21 more streams on the successor. It makes additional
connections as needed to exercise every target HTTP worker. During
drain it alternates between the original and successor HTTP endpoints
and verifies that both paths allocate successor request IDs.
A separate hybrid layout exercises 20 streams without cross-process DMA.
The fixture sets `KEEL_MOCK_COMPLETION_DELAY_US=500` for its workers so
early streams remain open while the remaining requests enter. Managed mock
sessions accept an optional unsigned microsecond delay through this variable.
The default adds no delay. Real engines do not consume it.
Verify the signed-off lane count, previous gateway refusal, worker and
replica identities, terminal frame count, usage and eventual idle state.
The fixture's discard policy is for disposable mock cache during cleanup.

Measure these separate dimensions in release builds. Do not add the
times together or report a component test as an end-to-end pause.
Run the large cases **sequentially**. Check cgroup headroom including
tmpfs and other jobs. The full directory fixture alone can use over
70 GiB of RAM. Its virtual address space also includes multiple dense
sets of untouched slots. Start with the defaults on smaller machines.

```sh
cargo test --locked --release -p keel-router --lib owner_thread_inflight_handoff -- --ignored --nocapture
KEEL_BENCH_SLOTS=1577153977 KEEL_BENCH_STORAGE=1445649336 KEEL_BENCH_PAGES=194900000 \
  cargo test --locked --release -p keel-pages --features serde --test migration_scale full_directory_precopy -- --ignored --nocapture
KEEL_HISTORY_SCALE=full cargo test --locked --release -p keel-accounting --test migration_scale -- --ignored --nocapture
KEEL_TEST_HANDOFF_MIB=14336 cargo test --locked --release -p keel-models --lib large_owner_transfer -- --ignored --nocapture
```

The router fixture exercises in-flight transfer receipts and queue state.
The directory fixture processes writes during cooperative pre-copy and
after the base cut. The history fixture verifies replay against a fresh
full export. The last test exercises opaque synthetic component bytes
and authenticated TCP framing, without decoding model state. Set
`KEEL_TEST_HANDOFF_MUTABLE=1` for a large mutable component instead of
the preinstalled cache baseline. Include the controller's copy round
logs and observed pause separately from target startup and readiness.
Only a representative cross-host GPU run can verify the production
transfer budget, actual RDMA access and sustained admission under load.
