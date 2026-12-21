# Prompt rendering

A model turns a [normalized conversation](request-normalization.md) and
planned images into a prompt. The [`Model` interface](../../crates/keel-render/src/lib.rs)
returns three related values from `prepare`.

| Value | Consumer | Purpose |
| --- | --- | --- |
| `Rendered` | Tokenizer | Text, literal byte ranges, media slots and chunk cuts |
| `Generation` | Job encoder | Sampling options, stop conditions, output limits and constraints |
| `OutputSpec` | Output parser | Initial reasoning state, enabled tools, call policy and response format |

Keeping the output specification with the prompt matters when generation
continues an assistant message. The parser must start in the same state in
which the renderer left the model.

For a [movable writer](streaming.md#moving-an-output-writer), rebuild the
parser from the original model and serialized `OutputInit` before importing
its cursor. The factory input binds the schema and publication policy.
Compiled validators stay local. A pause preserves the decoder suffix and
any partial marker or JSON escape. Only a terminal generation event should
invoke `finish`. During DeepSeek-V4.1 Strict restore, an open atomic publisher must
match the declared tool at its saved index. Completed calls waiting for
group publication must use declared identities and matching payload kinds.
Compat can retain a model-supplied name for an unknown function.

## DeepSeek V4.1 history

DeepSeek V4.1 reads tool results by position. The adapter uses normalized
call IDs when preparing a prompt, including for Messages token counting.
It leaves the normalized request intact.

- Each assistant call group owns the consecutive tool messages immediately
  following it. A later group can reuse the same IDs. Results with no
  resolved ID or no preceding call are omitted. If no generation position
  remains, preparation fails with `invalid_generation_boundary`.
- For unique call IDs, identical normalized results collapse to one.
  A readable result takes precedence over a lone `[interrupted]` text
  block unless the client explicitly marked that block as successful
  (`is_error: false`). Duplicate call IDs within a group, distinct
  conflicting results or results belonging to earlier groups disable
  automatic selection and padding for that group.
- A partial group receives `[interrupted]` in each missing slot. A group
  with no results receives these markers only when followed by a user
  message with text or an image. A later result before reuse of the ID
  suppresses padding for the group. Results stay on their side of
  intervening instructions. The adapter can insert up to 1,024 markers
  per request. Exceeding this budget returns `too_many_missing_tool_results`.
- A final assistant message can continue text, reasoning or calls. A
  trailing call group with no results is left open. A final assistant
  item containing only opaque reasoning after a user or tool message
  supplies no prefix, so generation starts at the preceding turn boundary.

## Preserve the distinction between text and control tokens

[`PromptBuilder`](../../crates/keel-render/src/prompt.rs) writes model markup
directly. When it writes client text, it records occurrences of special token
spellings as literal ranges. Each occurrence gets its own ordinary text
encoding. For example, a user quoting a role marker cannot open a new model
turn. This rule also applies to tool names, strings in arguments, and JSON
keys and values. The [Python-compatible JSON writer](../../crates/keel-render/src/pyjson.rs)
preserves the formatting choices that affect the resulting tokens.

`PromptBuilder::truncate_to` takes a byte limit. A limit inside a UTF-8
character rounds down to the preceding character boundary. Truncation
discards incomplete literal ranges and media slots.

A media slot identifies an image by index and records the placeholder offset.
A cut records the cache class beginning at a byte offset. After rendering,
[tokenization](tokenization.md) expands each placeholder and computes token
ranges for the media spans. In DeepSeek-V4.1 batches, Engram lookup boundaries
must cover the flat token array in order. Positions advance by one within
each request. The host checks these invariants before writing rows or
masks. The client checks staging extents against the negotiated layout and
verifies sealed Record272 layer sizes before attachment.
