# Add a model adapter

Read [Framework boundaries](framework-boundaries.md) before defining a new capability.

A model adapter connects a normalized request to a checkpoint, an engine,
and an output parser. Start with one text-only request on a single replica.
Add media, distributed handoff, and specialized scheduling as the model
requires them.

## Start with a CPU example

[keel-serving](../../crates/keel-serving/src/lib.rs) owns service assembly.
An application can implement its contracts without depending on any model
crate. The [custom module](../../crates/keel-models/src/custom/mod.rs)
re-exports adapter components and provides optional checkpoint and vLLM helpers. The
[text example](../../crates/keel-models/examples/custom_text.rs) needs only
a template, a checkpoint loader, and a deployment profile. Try it with a
synthetic ByteLevel tokenizer and a mock engine.

```sh
cargo run --locked -p keel-models --example custom_text -- all-in-one --mock --bind 127.0.0.1:8000
```

In a second shell, wait for readiness and request a stream.

```sh
curl -fsS http://127.0.0.1:8000/ready
curl -fsSN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"custom-text","messages":[{"role":"user","content":"Hello"}],"max_tokens":8,"stream":true}'
```

Expect a final `data: [DONE]`. Stop the server with Ctrl+C. For two
processes on one host, follow the [managed example](../getting-started/distributed-serving.md)
with `target/debug/examples/custom_text` as the executable. Set
`model_id = "custom-text"` in a copy of the master configuration and keep
`mock = true`. The example supports mock execution only.

## Try reasoning and tools

The [custom_tools example](../../crates/keel-models/examples/custom_tools/main.rs)
uses the public adapter API with the [bundled model disabled](building.md#build-without-a-bundled-model).
Run the mock with a fixed function call.

```sh
cargo run --locked -p keel-models --no-default-features --example custom_tools -- \
  all-in-one --mock --reply tool --bind 127.0.0.1:8000
```

Once `/ready` succeeds, send a matching request.

```sh
curl -fsSN http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"custom-tools","messages":[{"role":"user","content":"Say hello"}],
       "stream":true,"tool_choice":"required",
       "tools":[{"type":"function","function":{"name":"echo","strict":true,
       "parameters":{"type":"object","required":["text"],"additionalProperties":false,
       "properties":{"text":{"type":"string"}}}}}]}'
```

Expect `reasoning_content`, a call to `echo` with `{"text":"hello"}`, a
`tool_calls` finish reason and `[DONE]`. The [deployment](../../crates/keel-models/examples/custom_tools/deployment.rs)
selects a script at startup. Use `--reply text` (default), `reasoning` or
`json` for the other scripts. The JSON script returns `{"answer":42}`.
Use `response_format` with `json_object` or a matching `json_schema` to
exercise validation. For managed processes, set `model.reply` in the master
configuration. Speculative decoding must be disabled.

The [model](../../crates/keel-models/examples/custom_tools/model.rs) resolves
function declarations once and carries their identities and strict schemas
through `OutputInit`. The [parser](../../crates/keel-models/examples/custom_tools/output.rs)
recognizes an optional `<think>...</think>` prefix followed by text or
`<tool_call>` records. Write `name` before the `arguments` object so incremental
publication can identify the function first. A marker inside a JSON string
is data. `JsonPrefix::is_complete` detects a syntactically closed value.
A failed `feed` permanently rejects the prefix. Start a fresh parser for the
next value. Check the entire value against its schema before committing an atomic call.
A required function or allowlist must resolve to at least one eligible tool.
A complete, valid JSON response is published even if its last token uses
the remaining budget. A truncated JSON prefix stays buffered.
The example rejects unresolvable strict schemas at preparation time and
uses `keel_render::codec::compile_local_schema` without external retrieval.

## 1. Define the checkpoint contract

In your application or [keel-models](../../crates/keel-models/src/lib.rs),
expose a loader that accepts a checkpoint directory and serving policy. Verify
the model type, vocabulary, context limit, and special token IDs at load time.
Register the model and its aliases in `keel_render::Models` if your caller
uses that registry. The serving binary also needs to construct the adapter
and select a compatible engine.

For a plain text template, construct [TextModel](../../crates/keel-serving/src/text.rs)
with a `keel_tokenize::Tokenizer` (which `TextModel::new` wraps in `ByteLevel`),
a context limit and an ordered list of terminal spellings. The first terminal supplies EOS. Further terminals become stop IDs.
Use `PromptBuilder::text` for client text and `markup` for template syntax.
The template owns message validation and may capture checkpoint settings.
The adapter handles plain text and common sampling controls. Models with
reasoning, tools, media or extra engine fields can use the components below.

Implement [Model and Tokenization](../../crates/keel-render/src/lib.rs).
Keep the immutable configuration shareable across requests.

| Method | Responsibility |
| --- | --- |
| `id` | Return the canonical served identifier. |
| `prepare` | Convert the request and planned media into a rendered prompt, generation settings, and output specification. |
| `planner` | Return a geometry planner for images or `None` for a text-only model. |
| `tokenization` | Supply a tokenizer, chunk policy, media expander, and per-generation detokenizer. |
| `output` | Construct a fresh parser for the generation's output specification. |

| Component | What the model provides |
| --- | --- |
| [Sampling](../../crates/keel-render/src/generation.rs) | Output defaults and limits, sampling defaults and banned IDs. Apply model-specific overrides after resolution. |
| [ByteLevel](../../crates/keel-render/src/tokenize.rs) | Control IDs, chunk sizes and an optional placeholder repeated for the planned media token count. |
| [Tool resolution](../../crates/keel-render/src/tools.rs) | Function name qualification and placement of declarations in the prompt. Apply the same resolved tools to generation and output. |
| [Output components](../../crates/keel-render/src/output/parse.rs) | Terminal spellings for text, or a grammar using marker matching and incremental JSON prefix checks. Validate completed values separately. |

Test special tokens in user text separately from markers added by the template.
Preserve the final reasoning or tool state when continuing a partial response.

## 2. Build the job

Implement [JobEncoder](../../crates/keel-preprocess/src/lib.rs). Return the
checkpoint's context limit and resolve the output budget in `job_parameters`
after tokenization and media expansion. Populate `JobParameters` as follows.

- `max_new_tokens` and `sampling` carry the effective limits and common
  controls. `generation_to_sampling` includes EOS and deduplicates stop IDs.
- `engine_extra` is empty or contains encoded `GenerationOptions`. Include
  portable vendor schema identities and payloads here. The session assigns
  the numeric IDs when constructing `GenerationSpec`. To request scores, set
  `Prepared.generation.logprobs` (copied into `PreprocessedJob.logprobs` by the
  preprocessor); `JobParameters` itself has no `logprobs` field. When constructing a
  `PreprocessedJob` directly, convert the bytes with `engine_extra: bytes.into()`
  or use `Default::default()` for empty options. The immutable `EngineExtra`
  serializes as the original bytes and derives its capability requirements
  locally. Replacing it recomputes the requirements. Malformed options
  are ineligible for placement.
- `output_init` carries enough information to reconstruct the parser on a
  different node. Use [OutputInit](../../crates/keel-render/src/codec.rs)
  when the portable codec represents all required state.
- `policy_meta` carries scheduling data, if needed.

The [generation helpers](../../crates/keel-preprocess/src/generation.rs)
resolve the context budget and build a portable job. Apply any model-specific
budget adjustments before encoding extra fields. The shared launcher builds
the preprocessor for each worker. For direct assembly, use
`keel_preprocess::build_handler` for the shared input pipeline.
`generation::job` submits the resolved minimum probability, token exclusions
and immediate constraint when present. For a different activation boundary,
use `generation::options`. If the adapter already owns serialized input,
`generation::standard_options` takes ownership of the banned IDs and
optional serialized constraint. Append any vendor records and call
`generation::job_with_options`. Pass empty options for a scripted backend
that relies on parser-side validation.

Provide `JobEncoder::tokenizer_id` for exact model binding. Use
[checkpoint helpers](../../crates/keel-models/src/custom/checkpoint.rs)
only with a matching engine digest convention. The tokenizer's in-process
fingerprint also covers implementation versions. Keyed placement
uses the registered page size and numerical fingerprint. A private request
runtime can omit keys. Implement `Deployment::request_spawn` for request
scheduling, or `launch` for a managed step engine. The bundled adapter's
job encoder shows how to separate engine parameters from parser
initialization.

## 3. Assemble a serving path

Implement [Profile](../../crates/keel-serving/src/config.rs) and
[Deployment](../../crates/keel-serving/src/serving/mod.rs) on a marker
type. The same deployment can be embedded in an application or run by a
dedicated executable. The high-level API owns the runtime loops for its role.
Applications that already drive their own loops can assemble the
[lower-level sources](../components/runtime.md) directly.

### Embed a service

Construct [`keel_serving::Serving`](../../crates/keel-serving/src/serving/lifecycle.rs)
with one typed configuration. The constructors also work through
`keel_models::custom::serving`. They leave process signals and exit status
to the host.

| Constructor | Configuration | Readiness |
| --- | --- | --- |
| `Serving::master` | `MasterConfig<D>` | Local control services are running. If HTTP generation is enabled, every HTTP worker has a live route. |
| `Serving::gateway` | `GatewayConfig<D>` | The route probe found the configured model, tier and preprocessing path. |
| `Serving::node` | `NodeConfig<D>` | The managed agent has a controller session. A registered standby agent can be ready without an active workload. |
| `Serving::standalone` | [`StandaloneConfig<D>`](../../crates/keel-serving/src/serving/settings.rs) | `ServeMode::AllInOne` and `Gateway` require a live route, `Node` requires registration and `Router` requires local source attachment. |

Call `start()` on a blocking thread. It waits for local assembly and returns
a `ServingHandle` or a `ServeError`. Read `endpoints()` for actual listener
addresses, including ephemeral ports. A managed node reports local startup
after the control driver attaches. Its readiness follows the exact controller
session, including while a synchronous assignment is loading. Use `is_ready()` for a live check or
`wait_ready(timeout)` to bound a wait. A timeout leaves ownership with the
caller. If `is_finished()` is true, consume the handle with `join()` to
retrieve the result. Readiness can change during normal operation.

Acquire `shutdown_handle()` before startup or from the running handle.
Its clones can `request()` an idempotent drain of that instance. A synchronous
backend start can finish before the supervisor observes the request.
`shutdown()` requests a drain and joins the supervisor. Both `shutdown()`
and `join()` block and belong on the host's control thread. Dropping the
handle only requests shutdown. Join before reusing listener addresses or
releasing shared resources. Give each instance distinct addresses, names
for shared transports and writable storage paths.

The default `Recording::Host` leaves recorder installation, export and
administration to the application. Choose `recording(Recording::Service)`
to let this service install and drain the [process recorder](../operations/observability.md#deployment).
Several instances can share host recording. Keep their IDs disjoint because
recorder data and metrics share a process scope.

### Run a dedicated executable

The executable can call `keel_serving::run::<YourDeployment>()` or pass the
remaining arguments without the program name to `run_with_args::<YourDeployment>`.
These process entry points select service-owned recording, install termination
handlers for serving roles and exit on errors. Keep CLI parsing, process signals
and exit codes in the outer launcher. Wire new roles through the same typed
assembly, startup notification, live readiness and drain paths.

### Choose deployment hooks

- For asynchronous journal subscriptions, configure an external command
  or implement `Deployment::embedded_hook` using [custom::hooks](../reference/hooks.md).
- Set `MODEL_ID`, the default `PAGE_TOKENS` and a stable billing `NAMESPACE`.
  Return false from `uses_cuda` for host-only backends.
  Set `Deployment::HAS_AUXILIARY_HOST` only for a separate process that needs
  its own [CPU pool](../reference/configuration.md#cpu-affinity-and-numa-binding).
  Override `profile_startup()` to opt into workload timing logs.
- Use named, serializable structs with defaults for `ModelOptions`,
  `ReplicaOptions` and `Hardware`. Use `Empty` for unused sections.
  The Rust field is `backend`. Its fields flatten into the existing TOML
  model, role and hardware tables, so avoid common field names.
  [Assignments](../../crates/keel-serving/src/config/assignment.rs)
  carry model and replica options in their respective JSON objects.
  Hardware settings remain on the node unless explicitly advertised by
  `describe` in the [control protocol](../protocols/control-plane.md#joining-and-changing-roles).
  Map additional standalone flags in `parse_option` and list them in
  `extra_usage()`. Its default empty string hides the optional section.
- Implement `load` and `initial_domain`. A colocated replica supplies its
  negotiated domain. Workers without one need the model's initial domain.
  Gateway probes update it when the router reports the active layout.
  Override `preprocess` to configure worker limits or media fetching.
- Each [replica plan](../../crates/keel-serving/src/serving/launch.rs)
  passes common checks and `validate_plan` before group startup. The hook
  sees the final host speculation options and CPU placement. Role changes
  and cold rebuilds validate the target plan with the same overrides.
  Implement `launch` for a real backend. Resolve the selected session with
  `caches.resolve(driver.capabilities())`, bind its workspace using the
  returned cache and return the managed replica. [ReplicaTarget](../../crates/keel-node/src/launch.rs)
  can assemble a negotiated session with the default batch policy and a
  component builder. Use `assemble_with_policy` for a custom batch policy.
  Both entry points require step scheduling, a managed workspace and a
  supported role. Their error type must implement `From<ReplicaError>`.
  The same bound applies to `NodeReplicaBuilder::launch`, which checks that
  the launcher returns the shared cache supplied to it.
  Keep backend capability checks, restart safety and
  component order in the adapter. The bundled adapter's deployment
  demonstrates this split. Mock models can supply `write_mock`,
  `configure_mock` and `compose_mock`. Return a configuration error from
  `configure_mock` before the engine starts if a script cannot be encoded.
  See [deterministic mock output](testing.md#deterministic-mock-output).

The optional [vLLM launcher](../../crates/keel-models/src/custom/vllm.rs)
takes the implementation name explicitly. The adapter configures model limits
and additional flags. Other supervised backends can use
[process placement](../../crates/keel-serving/src/process.rs) independently.
Each supplied placement replaces prior entries for its environment key.
The request launcher applies the assigned CPU mask and per-rank CPU sets
while preserving the backend's device selection.
`SessionDriver::spawn_selected` takes the requested `&KvPoolSpec` before the validation callback and checks the backing before selection. Bind
optional buffers before `EngineSession::bind_selected`. For parallel launches,
`ReplicaGroup::launch_parallel` selects a [local cache partition](../components/node.md#local-cache-partitions)
for every negotiated session and passes that cache to its bind callback.
A custom
`launch_group` may return replicas out of order. Supply exactly one matching
endpoint, role, tier and cache binding per plan. The launcher restores plan order before
applying media policies and attaching restart hooks. An inconsistent group
is shut down before publication.
`Deployment::role_restart_plan` receives the target plan and an optional
reference to the original supervised launch. Carry over only the local
resources the adapter can reuse.

For [live configuration](../operations/runtime-configuration.md), expose
only model options suitable for future assignments through
`Profile::ASSIGNMENT_OPTIONS`. List each serialized JSON key once. The
master checks the default and current `ModelOptions` objects, including
when applying updates. Use explicit `null` for absent options and avoid
`skip_serializing_if` on these keys. Common model and assignment keys are
reserved. Provide `generation_defaults` and `prepare_generation` to support
online generation edits. [generation::prepare](../../crates/keel-serving/src/generation.rs)
can deserialize and validate a typed policy before capturing it in a renderer.
Use `generation::prepare_with` to bind local checkpoint data or compile a
different runtime representation once per worker revision. The master can
validate the serialized policy without running that binding step.
`Sampling::validate` checks common limits and defaults.
A master without a local model calls `prepare_generation(None, settings)`
for validation. A worker with a model captures
the compiled policy in the request renderer. Keep immutable checkpoint
properties and credentials out of the administrative view.

The default `output_factory` uses the portable codec. Override it when
the decode node needs a different parser initialization format.
[RenderOutputFactory](../../crates/keel-node/src/output.rs) reconstructs a detokenizer and parser per generation and
chooses [tool publication boundaries](../concepts/streaming.md#publication-and-retries) for each delivery mode. Check the requested
model at ingress because the factory falls back to its default model.

Launch an engine with matching execution modes, KV kinds, and rank layouts.
See [implementing an engine](implementing-an-engine.md) if the backend needs a
new adapter. Install optional `ReplicaComponent` implementations before
building the replica. Declare how they hold resources through submission,
cancellation, completion, and engine replacement.

The launcher applies the [service configuration](../../crates/keel-serving/src/qos.rs)
and calls `scheduling` before constructing the router. Override `media_units`
to price non-text work, `scheduling` to supply cost models and selection rules,
or `assigner` to replace template-driven node placement. The
[billing policy](../../crates/keel-billing/src/lib.rs) and preprocessing
hooks must use the same [billing namespace](../components/accounting.md#billing-policy)
for key derivation and snapshot compatibility.

For direct assembly of shared pools, construct `keel_qos::QosPolicy` with calibrated costs and
a Vision work function. Call `with_qos(groups)?.into_router(model_id, config)`
with a [QosConfig](../components/qos.md) to install a matching `QosPlanner`. Both
are independent of the model crate. A bundled adapter supplies patch geometry.
Use [HistoryStore](../../crates/keel-accounting/src/lib.rs) for optional
request-scoped reporting. Keep identity selection and the mapping from
physical and logical hits to response usage in the application.

Reuse the default batch policy where possible. Specialize the
[router policies](../../crates/keel-router/src/policy.rs) for placement and
resource decisions and `BatchPolicy` for replica-local steps. For an example,
compare the bundled adapter's placement policy with its replica construction.

### Describe physical KV packing

Install the application's [packing descriptors](../../crates/keel-engine/src/packing.rs)
in `Deployment::register_transfers` before allocating a workspace, a host
tier or a file tier. Keep the transfer planners needed by the deployment.
For direct assembly, call `Layouts::register_packings` on each layout
registry before its first lookup. Supply the complete table in one call.
Concurrent installations of an identical table are safe. A different table
is rejected once a registry has resolved any packing.

The engine's `KvRankSpec::packing` identifies the representation. Keep all
interpretation of backend names in the adapter. Unregistered names get
pool backing and whole-slot copies. Use that default only when copying
an entire slot is valid for a partial branch. The adapter must use
consistent packing identifiers and semantics across peers sharing a cache
domain. Change the engine's compatibility fingerprint when the same names
acquire different semantics.

- `KvPacking::with_planes` takes the ordered per-row byte widths of all
  consecutive planes in a fixed page part. A part of `n` bytes holds
  `q = n / sum(widths)` rows. Each part must have a positive, integral
  row count dividing the page size in tokens. A tail copies exactly the
  complete rows of each plane, using the separate strides of the two
  regions. Different parts may have different compression ratios. A
  cross-layout byte-slice route can copy a planar tail only when the slice
  maps one complete rank to another with compatible geometry. For other
  arrangements supply a plane-aware custom transfer. Leased request
  backends without a step page width expose only whole objects.
- `PackingBacking::Pool` follows the workspace policy. `Host` places an
  exchange buffer on the rank's host NUMA node. The capacity search and
  binding use the same backing decision. Host exchange bytes are excluded
  from device KV charges. When a device pool places an `EveryPage` rank
  on the host, bound the page count with explicit slots, a finite
  `MemoryPolicy::max_pages` or an arena capacity. Device headroom alone
  cannot determine the host allocation.
- `HostSnapshot` also nominates the host slot that the replay adapter
  reads after a completed save. It requires a single fixed handoff part
  on every rank of exactly one kind. The adapter decodes the slot while
  pinned. All ranks must agree before the state is eligible for reuse.

The workspace caches the metadata kind and every local rank placement
retains its plane geometry. Reattachment preserves those bindings. A cold
replacement must agree with the receiving node's registry before region
migration. The bundled adapter installs its table for both managed and direct
launches.

## 4. Validate the integration

1. Compare prompt bytes, token IDs, media positions, and stop conditions
   against checkpoint fixtures. Exercise both the exact context limit and
   the first request beyond it.
2. Round-trip the output specification. Split a tool call and a multibyte
   character across token batches, then test cancellation during each.
3. Run a full HTTP request with a mock engine. Repeat with the actual backend
   in dry-run mode where supported. Verify startup errors and resource cleanup.
4. On target hardware, compare uncached prefill, prefix reuse, and handoff
   against the same reference inputs. Validate each advertised optional
   capability separately, including numerical behavior across TP ranks.

See the [serving tests](../../crates/keel-models/tests/serving_e2e.rs) and
[documentation index](../README.md).
