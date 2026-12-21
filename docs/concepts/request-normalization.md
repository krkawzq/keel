# Request normalization

[`keel_protocol::convert`](../../crates/keel-protocol/src/lib.rs) takes a
surface, the original body bytes and HTTP headers. It returns an `Incoming`
value with two independent parts.

- `Request` represents the ordered conversation, tool declarations, generation
  options and cache hints used by the model adapter.
- `Envelope` preserves the response surface and presentation options. Examples
  include the Responses `include` list, Chat reasoning exclusion, and the
  Messages API version, beta headers and thinking display preference.

A request can therefore select the same prompt and different response formats.
Use the converter for external traffic. Direct deserialization into
[`Request`](../../crates/keel-protocol/src/request.rs) expects normalized data.

## Field mapping

| Normalized field | Chat Completions | Messages and token counting | Responses |
| --- | --- | --- | --- |
| Conversation | `messages` | Leading `system`, then `messages` | Leading `instructions`, then `input` |
| Output budget | `max_completion_tokens`, `max_tokens`, `max_output_tokens` | `max_tokens`, `max_completion_tokens`, `max_output_tokens` | `max_output_tokens`, `max_completion_tokens`, `max_tokens` |
| Stop strings | `stop` | `stop_sequences` | Unset |
| Reasoning effort | `reasoning_effort`, then `reasoning.effort` | `output_config.effort`, then `reasoning_effort` | `reasoning.effort` |
| Thinking budget | `thinking_token_budget`, then `reasoning.max_tokens` | `thinking.budget_tokens` | Top-level aliases only |
| Output format | `response_format` | `output_config.format`, then `output_format` | `text.format` |
| User | `user`, then `user_id` | `metadata.user_id` | `user` |

All paths read `model`, `temperature`, `top_p`, `stream` and the string field `cache_salt`.
After surface-specific parsing, all surfaces also fall back to the top-level
`thinking_token_budget` or `thinking_budget` fields when no thinking budget
was set.
The converter accepts a wider set of fields than any individual model consumes.
[Rendering](rendering.md) applies model-specific constraints. The gateway
chooses the routing tier from [HTTP headers](../reference/http-api.md#routing-headers)
independently of `service_tier`.

Responses accepts a string, a single item object, or an item array (including
string entries) as `input`. For item arrays, it combines reasoning, assistant
text and tool calls into assistant turns.
A call output closes the pending turn and becomes a tool result. Messages
content blocks can similarly produce multiple normalized messages.

For Chat assistant messages and assistant messages inside Responses, the
first nonempty string from `reasoning_content` and `reasoning` wins. If
neither provides text, the converter uses assistant thinking blocks, then
text from `reasoning_details`. An empty string supplied by a proxy does
not suppress readable history. Messages thinking text can be replayed
without a signature. Nonempty signatures and encrypted reasoning stay
opaque. Responses reasoning items prefer `reasoning_text` content over
`summary_text` and accept encrypted content without a summary.

## Tool identity and history

The converter keeps client-executed functions, custom tools and namespaced
functions. Hosted tools such as web search and code execution do not enter the
callable set. A custom tool carries free text. Its grammar does not configure
a decoder. Keep the entire client-side call and result history when continuing
a conversation.

[`ToolTable`](../../crates/keel-protocol/src/tool_names.rs) keys declarations
by kind, namespace and original name. The first duplicate wins. A Responses
namespace produces names such as `fs__read`. Chat's native function namespace
can produce `fs::read`. A collision in the model namespace adds `__2`, `__3`
and so on. The table retains the original identity for output.

The [dialogue builder](../../crates/keel-protocol/src/dialogue.rs) removes
trailing assistant placeholders and supplies missing call IDs from `call_1`
onward, skipping reserved values. Explicit matches claim calls first. A result
without an ID can then consume a compatible unclaimed call in the current user
turn. A new user message with content clears that pool. This prevents a missing
ID from binding to an unrelated call earlier in the conversation.

Model adapters decide how to represent missing results. See the
[DeepSeek V4.1 history rules](rendering.md#deepseek-v41-history) for
positional results and assistant continuation.

## Cache identity

[`SaltConfig`](../../crates/keel-protocol/src/salt.rs) derives physical and
billing salts independently. The default physical source is `cache_salt`.
Billing has no default sources. Configured sources can also select the user,
safety identifier, prompt cache key, a metadata key or named extra bytes.
An empty string counts as present. An entirely absent source set yields no ID.

Each domain uses a separate prefix and an ordered XXH3-128 input. Each source
contributes a tag, a length-prefixed name where applicable, a presence flag and
length-prefixed bytes. Lengths are little-endian u64 values. The physical ID
becomes 16 little-endian tenant bytes. The billing ID controls logical coverage.
Explicit gateway values take precedence at preprocessing. A deployment can
also pass an accounting identity derived from a request field. The
[billing configuration](../reference/configuration.md#cache-accounting)
controls its use. Missing and malformed identities stay distinct. When
selected for billing, a malformed field receives no cache discount.
The router separately configures physical sharing. Neither salt partitions the
[token chunk cache](tokenization.md#shared-chunk-cache).

## Validation boundary

Malformed JSON, invalid UTF-8 or excessive nesting (limit 128) yields
`InvalidJson`. A non-object body yields `InvalidBody`. A conversation with no
remaining messages yields `NoMessages`. Unsupported items and ill-typed optional
fields may disappear during conversion. Image validation and context checks
run later. See the [normalization cases](../../crates/keel-protocol/tests/normalization.rs)
for examples of ambiguous tool histories and namespace collisions.

## Preprocessing under load

The preprocessing worker checks local RPC liveness before decoding a queued
request or spending a [worker permit](../components/gateway.md#tier-admission).
This applies to prompt preparation and media decoding. Remote calls have
no local deadline at the receiver. Dropping the worker cancels its queued
work and signals deferred preprocessing waits even when the host runtime
stays alive. Running CPU tasks release their permits when they return.

Remote preprocessing and media decoding share a call table scoped to a Link
session. Disconnecting a peer retires that table before the worker accepts
replacement calls with the same IDs. The worker cancels up to 128 retired
tasks per turn. A cancelled decode releases its own task and leaves the
request's retained media available to other consumers.

The worker tracks the insertion time of each retained media blob and the
most recent cancellation of each request. A periodic cleanup processes up
to 128 expired entries per loop turn, sharing that budget across blobs
and cancellation records. It resumes after polling incoming messages,
using the same expiration cutoff. Explicit removal and cancellation
still release the request's blobs immediately.
