# Implement an engine

Choose the scheduler owner first. A request engine accepts prepared token IDs and owns iteration. A step engine runs the operation list and batch selected by Keel. Both return token IDs and optional scores to the same validator. Follow [capability negotiation](../protocols/capability-negotiation.md), [engine IPC](../protocols/engine-ipc.md) and [extension records](../protocols/engine-extensions.md).

## Establish a session

Implement [EngineHandler](../../crates/keel-engine-protocol/src/slave.rs) or an equivalent coordinator. Accept the inherited Unix stream or use a listener. Check the nonce and schema digest before descriptor exchange. Offer the identity of the actual model, controls, tokenizer, numerical configuration and active adapter. Report a synthetic backend explicitly. Freeze one complete offered configuration and assign dense schema IDs at Select.

On the launch worker use `EngineClient::spawn` or `connect`, inspect `offer()`, choose a plan with `keel_engine::select_plan` (or `KvPoolSpec::select_plan`), call `select` and `attach_rings`, and bind with `EngineSession::bind`. For required components use `bind_with_buffers`, or attach the components to a selected `SessionDriver` before calling `bind_selected`. Check all rank receipts at Prepare. Activate and probe health before registration. The [mock](../../crates/keel-engine-mock/src/backend.rs) demonstrates both drivers.

## Integrate a request engine

A deployment can implement `Deployment::request_spawn` to supply a configured coordinator. The launcher selects Request, binds the session and constructs `RequestReplica`. Use `NodeMaster::add_request_runtime` before registration for an already prepared driver. Whole generation uses Hybrid and an authorized tier. Private storage needs no workspace. A native producer and consumer must additionally attest compatible handoff and connector semantics. A cache event supplies only a placement hint.

Admit a single sequence per stream. Send one decision, numbered deltas within cumulative token and byte credit, and one terminal result after acceptance. A rejected stream has no deltas or terminal result. Process cancellation while output is blocked. Retain a reservation until retirement and keep explicit transfer pins until release. Check [generation and continuation](../architecture/engine-contract.md#generation-and-continuation) before advertising exact resume.

### Run one native vLLM replica across nodes

The [native launcher](../../crates/keel-models/src/custom/native_vllm.rs)
builds both commands from one execution group. Member zero uses
`Deployment::request_spawn` and owns one Keel IPC session. Other members
use `Deployment::member_command` and run headless vLLM workers. By default all
members run `python -m vllm.keel --model-impl native_vllm`; with
`keel_python_dir` set they run `python -m keel_engine --adapter vllm` instead. The physical ranks belong
to the vLLM multiprocessing executor. Its dimensions go in
`native_args`, leaving the local Keel IPC coordinator at width one.
The group advertises a single Hybrid endpoint with private state.
The engine combines the service prefix and request cache scope when
salting its own cache. Keel does not export, migrate or hand off that KV.

The [text example](../../crates/keel-models/examples/native_vllm.rs)
uses the checkpoint's ByteLevel `tokenizer.json` and a plain-text prompt
template. Customize the renderer and terminal spellings for the checkpoint.
Use matching Keel and Python engine builds on both hosts, with the same model
files and a routable vLLM rendezvous address on member zero. The following
master configuration fragment describes two eight-GPU nodes.

```toml
[model]
model_id = "native-text"
model_path = "/models/chat"
terminal_tokens = ["<|endoftext|>"]
startup_timeout_secs = 900

[model.native]
max_model_len = 32768

[[roles.groups]]
name = "chat-pair"
members = [{ node = "west", gpus = 8 }, { node = "east", gpus = 8 }]
rendezvous = "10.0.0.1:29500"

[roles.groups.template]
role = "hybrid"
tier = "default"
parallelism = { tp = 8, pp = 2 }
max_seqs = 16
max_batch_tokens = 4096
```

Each [managed node](../getting-started/distributed-serving.md) supplies
its own node name, link addresses, master address and local runtime.
Set `VLLM_HOST_IP` per host when default interface selection is ambiguous.

```toml
[hardware]
cuda_devices = ["0", "1", "2", "3", "4", "5", "6", "7"]
python_bin = "/opt/python-engine/.venv/bin/python"
vllm_keel_dir = "/opt/python-engine"
```

Build with `cargo build --locked -p keel-models --no-default-features --example native_vllm`.
Use `target/debug/examples/native_vllm master --config master.toml` and
`target/debug/examples/native_vllm node --config node.toml` on the
respective hosts. Verify readiness and streamed generation with the target
checkpoint before admitting traffic.

The adapter requires consecutive global ranks, equal rank counts per node,
one local GPU per rank, and a single data-parallel world. TP × PP × PCP
determines the rank count. DCP shares ranks. Without PCP, DCP must divide TP.
With PCP, DCP can be one, PCP or TP × PCP. In the group template,
`parallelism.axes.pcp` selects PCP and `parallelism.axes.ep` enables expert
parallelism spanning TP × PCP. vLLM owns all collectives. Model and hardware
support for these combinations requires separate verification.
The example accepts text only and rejects Keel speculation and frontier state.

## Integrate a step engine

Use `Deployment::launch` or its group variant. Validate every rank mapping and enforce the selected memory ceiling. Warm up against the final allocation. A reattaching engine preserves every live byte throughout preparation. Install a model replay adapter if a prefix hit requires alignment, private state or additional history.

Apply operations in order and validate slot generations. Mixed with one explicit prompt token still uses the Prefill action. Decode may use an explicit pending input or a chained predecessor. Verify identifies a particular draft ticket. Reorder media rows, scores and status records back to member order. Report every operation even for a batch with no step. Never advertise capture by multiplying independent shape dimensions.

## Add an extension

Keep a vendor descriptor, codec, validity rules, C declarations and payload
tests together in the adapter. The core protocol owns framing, negotiation,
shared records and limits. A string match on a vendor name in the scheduler,
page manager or mock would force every backend to understand that model.
Project only the required behavior into generic capabilities. Decode and
validate the vendor payload against its enclosing operation at the endpoint
before reading any snapshot or updating state. See the
[record rules](../protocols/engine-extensions.md) and the bundled adapter's
wire codec.

For a mock session, add the descriptors to `MockConfig.extensions`. The
standalone mock checks negotiated restore envelopes. To test payload
semantics, pass the adapter's validator to
[`run_slave_with_restore_hook`](../../crates/keel-engine-mock/src/lib.rs).
Each known restore record reaches the hook after registry validation. Return
`Ok(None)` for a record with no effect on the source position, `Ok(Some(cut))`
for a snapshot read at a specific cut, or an error to reject the operation.
All source positions must agree. An operation without a source override
reads at its replay cursor. The callback belongs to the serving process
and never travels in JSON. An adapter contract test checks both the
subprocess handshake and socket-pair restoration with malformed inputs.

## Drive the reactor

Register each runtime's stable descriptor and earliest deadline. Bound poll work and immediately schedule another turn on ReadyAgain. Retain rejected commands in the caller. A full ring leaves work unpublished. After publication, retain all mappings and input pins through completion or a proven fence. An uncertain activation fences the destination. Keep the first producer token out of the client stream until decoder activation.

## Verify interoperability

From the Keel repository root, provide a Python environment that can import the adjacent backend. Adjust the interpreter path to match your environment.

```sh
export KEEL_VLLM_REPO="$(realpath ../python-engine)"
export KEEL_VLLM_PYTHON="$KEEL_VLLM_REPO/.venv/bin/python"
test -x "$KEEL_VLLM_PYTHON" && test -f "$KEEL_VLLM_REPO/vllm/keel/__main__.py"
"$KEEL_VLLM_PYTHON" crates/keel-engine-protocol/scripts/gen_schema.py --vllm-root "$KEEL_VLLM_REPO" --check
cargo build -p keel-engine-mock
cargo test -p keel-engine-protocol
cargo test -p keel-models --no-default-features --example native_vllm -- --nocapture
cargo test -p keel-engine --test python_e2e -- --nocapture
cargo test -p keel-models --test serving_e2e deepseek_v41_full_http_to_sse_pd_stack_with_real_python_vllm_keel -- --nocapture
```

The [dummy engine test](../../crates/keel-engine/tests/python_e2e.rs) exercises layer-major mapping. The [serving test](../../crates/keel-models/tests/serving_e2e.rs) exercises HTTP through prefill, handoff, and streaming with a synthetic checkpoint in Python dry-run mode. Both can return early with a skip message if either path is missing. Check the output before recording a successful integration run.

For a device implementation, compare logits, emitted tokens, and KV contents against a full prefill at page boundaries, sliding-window boundaries, and odd and even replay positions. Test mixed batches, partial draft acceptance, and failed preparation with sentinels in populated pages. Test rank disagreement and delayed buffer reads separately. Dry runs cannot establish numerical equivalence, graph replay, or device concurrency.

The native example IPC test uses the actual Python argument parser,
coordinator, request adapter and Rust request runtime. A CPU stand-in for
`AsyncLLM` returns one token per request to check tenant isolation. The test
uses the in-tree `python/` SDK and requires Python 3.11+ as `python` on `PATH`
(or `KEEL_SDK_PYTHON`); it does not use `KEEL_VLLM_REPO` or `KEEL_VLLM_PYTHON`
and starts no GPU workers.
