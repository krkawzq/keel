# Control messaging

`keel-link` delivers typed messages, requests, and streams between endpoints
in one process, over Unix domain sockets, or over TCP. The
[control plane](../protocols/control-plane.md) uses it to issue commands and
report progress. KV transfers use [Transport](transport.md). Messages can
carry the region and slot identifiers needed to locate those bytes.

## Addressing and sessions

A `Link` represents one named process instance. An [address](../../crates/keel-link/src/id.rs)
pairs an endpoint ID with a peer handle. Keep the following scopes separate.

| Identifier | Scope and lifetime |
| --- | --- |
| `Peer` | A name mapped to a handle by one Link. `Peer::LOCAL` denotes this process. Resolve the name again on another Link. |
| `Incarnation` | One instance of a named process. A restart changes this value. |
| `SessionId` | One established connection. Reconnecting creates a new session even if the process survived. |
| `EpId` | FNV-1a 64-bit hash of the endpoint name's UTF-8 bytes. A replacement endpoint can reuse this ID. |
| `MethodId` | The same hash over the method name followed by its little-endian `u32` version. |
| Endpoint epoch | An application-supplied generation for fencing obsolete senders. |

Use a unique process name in `LinkConfig`. To accept connections set
`listen` to a `LinkAddr`, for example `unix:/run/keel/router.sock` or
`tcp:127.0.0.1:9100`. A dialer supplies the expected remote name, address,
and retry policy in `DialSpec`. `dial` returns a peer handle. Wait for
`PeerEvent::Up` or inspect `Link::session` before relying on connectivity.

An endpoint can watch a peer or `Watch::All`. An initial `Up` includes the
services that the peer announced during the handshake. Newly announced
endpoints produce `Announce` events. A lost session produces `Down` with
its session ID and reason. Compare that ID with the current binding before
discarding state. `Request::source_session` preserves the remote session
that delivered a queued request. `Envelope::source_session` captures the
same identity for one-way messages. `StreamRx::source_session` returns
the session ID of the stream opener. All three return `None` for local delivery.
Use `close_session_if(peer, (session, incarnation))` after a drain. It checks
both identifiers under the network lock and leaves a replacement session
untouched.
Use `Target::Session(addr, id)` to bind a remote send to the connection
that established ownership. Route resolution and the session check share
the same read lock. A replacement connection cannot receive that send.

The [connection manager](../../crates/keel-link/src/network.rs) keeps one
active session per peer. It resolves simultaneous dials deterministically,
rejects duplicate incarnations on an active connection, and replaces an
old incarnation with `DownReason::Restarted`. Default heartbeat and receive
timeout intervals are 500 ms and 3 s. The managed master and node set a
15 s session timeout. An established session measures receive inactivity
from incoming byte progress, including fragments of a large frame. A silent
peer can still time out with a partially assembled body. The handshake
deadline runs from connection creation. `Retry::Backoff` can reconnect after
loss. Exhausted retries produce `GaveUp`. Reconnection does not replay work.

## Drive the Link and its endpoints

Link progress and mailbox consumption are distinct operations.
`Endpoint::poll` removes one event. `Endpoint::poll_timeout` waits for an
event, so using it as the sole network driver can stall an otherwise healthy
connection.

| Integration | Driver |
| --- | --- |
| Dedicated thread | Call `Link::poll_wait` with a timeout that includes any spin time. Zero skips spinning. |
| External event loop | Watch `Link::wait_fd()` and call `Link::poll()` when ready. Watch separate endpoint descriptors for independent consumers. |
| [Keel runtime](runtime.md) | Enable the `runtime` feature, construct `Link::new_runtime`, and attach `link.runtime_source(callback)`. |

An attached [LinkSource](../../crates/keel-link/src/runtime.rs) exclusively
drives the Link until detach. It registers descriptors directly on the
runtime loop. Concurrent manual polling returns zero. The callback runs at
startup and on progress. A registration failure after attachment closes
the Link and reports the error through the callback.

For same-thread consumption, set `EndpointOpts::inline` and drain that
endpoint immediately after driving the Link. A delivery during the drive
can skip a redundant wake. If a callback stops at a work limit with more
events queued, return `Flow::Again` to continue.

## Select a delivery contract

- **One-way message.** `send` takes a `Message<T>`. Success means local
  admission. A missing local endpoint returns `NoEndpoint` synchronously.
  A remote sender receives no acknowledgment that a handler ran.
- **Request and reply.** `call` takes a `Method<Q, R>` and returns a
  `CallId`. Match `Incoming::Reply` by ID. A handler dispatches on
  `Request::method` and calls `take` with the descriptor to obtain the
  request value and a single-use `Responder<R>`.
- **Ordered stream.** `open_stream` takes a `StreamKind<H, T>` and an
  initial header. Retain the receiving `StreamRx` through the stream's
  lifetime. Use its `StreamId` to associate item and terminal events.

The caller registers a call before sending. Reply, cancellation, timeout,
session loss, and send rollback race to remove the same entry. Only the
winner can complete the call. A synchronous submission error leaves no
second completion to await. A recreated endpoint with the same name cannot
inherit its predecessor's replies. Large call and stream tables maintain
reverse indexes by endpoint allocation and remote session. Teardown can
visit the affected work directly even when many endpoints share a Link.
The indexes cost one membership per live local entry and two per remote
entry.

```mermaid
sequenceDiagram
    participant C as Caller
    participant L as Caller Link
    participant H as Handler
    C->>L: call
    L->>H: Call with correlation ID
    alt Reply wins
        H->>L: Reply
        L->>C: Incoming Reply with value
    else Cancellation wins
        C->>L: cancel
        L->>C: Incoming Reply with Cancelled
        L-->>H: Cancel if deliverable
        H-->>L: Late reply discarded
    end
```

A deadline expires the caller's entry with `Timeout`. Explicit cancellation
also attempts to notify the handler. If the timer expires a pending local
call or its caller endpoint is dropped, Link sends one `Incoming::Cancel`
to the original local handler if it is still alive. A replacement handler
cannot inherit this event. Neither timeout nor caller teardown sends a
remote cancellation. These events do not undo effects already applied.
A lost session can leave the caller uncertain whether a command executed.
Use a request identity and application-level reconciliation before retrying
an operation with side effects.

`Request::is_expired()` lets a receiver check whether a local call still
has a caller and time remaining before starting work. After decoding,
`Responder::is_expired()` provides the same check for deferred handlers.
Both are snapshots. Remote requests return false because the local call table has
no deadline for them.

A handler can reject a request explicitly. Dropping an undelegated responder
attempts to return `Rejected(Dropped)`. Serializing a responder delegates
the reply. The recipient needs a route to the original caller with the
matching incarnation. Set a deadline when delegation can fail.

## Ordering and backpressure

Within one source and destination endpoint pair, messages, calls, and stream
opens of the same priority retain send order. Concurrent producers serialize
at admission. Stream items and their end retain stream order. Different
priorities and different endpoint pairs have no shared ordering guarantee.

A socket writer finishes a partially written frame before taking another.
The urgent queue takes precedence at frame boundaries. Ordinary replies, errors,
control frames, stream closes, and credits use that queue. Ping and Pong
first flush pending data. If the writer still has a backlog or the socket
cannot accept any bytes, Link skips the probe to preserve urgent capacity.
A partially transmitted probe must finish in order. A cancellation follows
the original request's priority.
`Flush::Now` attempts immediate progress. `Flush::Defer` batches writes for
later progress, an explicit `Link::flush`, or an immediate write.
An attached runtime source receives a coalesced wake when a writer
first becomes dirty and attempts a final flush on detach.
`Link::has_runtime_driver()` reports current ownership. After detachment
the host must resume polling or attach a new source for continued progress.

Replies, stream termination, receiver closes, and credits have no
application retry handle. If one of these frames would exceed capacity,
the writer first tries to drain pending data. If admission still fails,
the driver fails the session so outstanding operations can terminate.

For a side-effect-free operation with a large response, use
`Responder::reply_bulk`. It sends the same Reply frame through the normal
queue. If the frame cannot be admitted, the sender returns `Full` and sends
an urgent `ReplyErr(Full)` on the original session. The receiver can finish
that call without losing other calls. Failure to deliver the error itself
still fails the session. Local replies bypass both socket queues.

| [Limit](../../crates/keel-link/src/config.rs) | Default | Behavior |
| --- | ---: | --- |
| `max_body` | 128 MiB | Maximum encoded body, including any stream prefix |
| `send_high_water` | 256 MiB | Normal queued bytes per connection, including headers. Normal cancellation and stream termination can bypass this limit. |
| `urgent_limit` | 16 MiB | An empty urgent queue can admit one otherwise valid oversized frame. |
| `recv_buffered` | 256 MiB | Live encoded buffer capacity plus an event allowance per buffer |
| `max_calls` | 65,536 | Outstanding calls per originating endpoint and peer |
| `max_peers` | 4,096 | Peer table limit for learned names. Explicit `Link::peer` reservations are trusted. Zero disables the cap. |

Local RPCs also have a destination limit shared by all callers. Each
endpoint can queue 1,024 normal and 64 urgent local requests independently.
With `force_encode`, each class also charges buffer capacity and event
storage against `recv_buffered` and `urgent_limit`, respectively. An empty
class can admit one valid request above its byte limit. Direct local
values only count toward the request limit because their nested heap
allocations are opaque to Link.

A full class rejects `call` synchronously with `Full`. Retry after the
receiver makes progress. A queued request keeps its slot until dequeue
even if its caller cancels or times out. Cancellation, one-way messages,
replies and stream events bypass these limits. The mailbox retains FIFO
order even when a request uses reserved urgent capacity.
These limits cover queued local requests only. Receivers must bound
work retained after dequeue.

When a normal message encounters `Full`, keep pending messages in order
per destination. `send_notify` arms a one-shot `Incoming::SendReady` for the
peer and priority. Attempts can share one notification. A disconnect can
also trigger it. Retry and handle another `Full` because the notification
reserves no capacity. Each priority tracks one pending wake per sending
endpoint. If several frames were refused, the smallest one determines
when to wake. Space checks use an ordered threshold index so a stalled
peer does not require scanning all senders on every retry. A recreated
endpoint starts with its own threshold. A normal frame that can never fit
returns `TooLarge` on this path. Plain `send` arms no notification.
`send_notify_ref` uses the same admission and notification rules. It encodes
a borrowed value for a wire destination and clones it for direct local delivery.

Stream credit counts items. The initial window defaults to 64 and must be
positive. At zero credit, a send returns `Full` and arms `Writable`.
The receiving endpoint accounts for consumption as it delivers each item,
returning credit in batches of `max(1, floor(window / 2))`. Wire queue
pressure can also return `Full` with credit remaining. In that case schedule
a retry after write progress. Waiting only for `Writable` can stall the
stream.

`StreamTx::try_send` returns `Ok(None)` on admission and `Ok(Some(value))` on temporary
backpressure. Retry the returned value before sending later items. A normal frame that
cannot fit even in an empty queue returns `TooLarge`. The credit and wire queue wakeup
rules above apply to both send methods.

`StreamTx::is_closed` distinguishes an observed terminal close from temporary
credit exhaustion without publishing an item. `StreamTx::end` finishes normally. Dropping an unfinished sender aborts
the stream. Dropping the receiver discards further items and signals
`Closed` to the sender. Session loss terminates associated streams and
pending calls with `PeerLost`.

When buffered delivery exceeds its limit, the Link pauses application
reads until usage falls to half the limit or below. During a pause, each
active connection's timer can process up to eight leading heartbeats,
reading only enough bytes to inspect the next header. It stops at any
other frame. A blocked data frame can still prevent heartbeats behind
it from reaching the receiver. Incomplete bodies of at least 8 KiB use
a separate assembly budget of `max(recv_buffered, max_body)`.
Connections waiting for assembly space queue in arrival order. Use
`receive_pressure()` to distinguish stalled consumers from incomplete
frames, then inspect per-session queued bytes and `late_replies` in
`Link::stats()`.

The `link.session.disconnected` event records `rx_idle_us` and `tx_idle_us`
for local receive and transmit inactivity, `rx_pending_bytes` for unread and
partially assembled data in userspace, `normal_queued` and `urgent_queued`
for queued wire bytes, and the `delivery_paused` and `assembly_waiting`
flags. For local admission failures, `rejected_frame_kind` identifies the
[frame type](#wire-format) that could not be queued. This distinguishes
queue exhaustion from a socket error with the same errno. These fields
describe the local driver at disconnect time.

## Move a service

A service name is a local routing alias. The application chooses its owner.
To move a role such as the master, announce the replacement with a higher
epoch. After validating the announcement, each participant raises
`Link::fence(source_ep, min_epoch)` and updates `set_route` for new traffic.
Changing a route leaves in-flight calls and streams bound to the old target.

Fences only advance. They apply to a **source endpoint ID across all peers**,
including local senders. Use a distinct endpoint name for each movable
role. Lower-epoch calls fail with `Fenced`, stream opens receive a close,
and one-way messages and stream items are discarded. Reconcile state that
arrived before the fence separately. See the
[migration test](../../crates/keel-link/tests/migration.rs).

## Wire format

Remote values use postcard. Decoding must consume the entire value.
The local path transfers a typed value directly unless `force_encode` is
enabled. Test both paths when changing a schema, and change the method
version for incompatible payloads.

Every socket frame starts with a [56-byte header](../../crates/keel-link/src/frame.rs).
Multibyte header fields use little-endian byte order.

| Offset | Type | Meaning |
| ---: | --- | --- |
| 0 | `u32` | Body bytes excluding the header |
| 4–7 | Four `u8` fields | Kind, zero, priority (0 normal or 1 urgent), zero |
| 8, 16 | Two `u64` fields | Source and destination endpoint IDs |
| 24, 32 | Two `u64` fields | Method ID and correlation ID |
| 40, 48 | Two `u64` fields | Source epoch and monotonic send timestamp in nanoseconds |

| Kind | Correlation | Body |
| --- | --- | --- |
| 1 Send | Zero | Message |
| 2 Call, 3 Reply, 4 ReplyErr, 5 Cancel | Call ID | Request, reply, error code, or empty respectively |
| 6 StreamOpen | Stream ID | Little-endian `u32` initial credit followed by the stream header |
| 7 StreamItem, 8 StreamEnd, 9 StreamClose | Stream ID | Item, optional terminal error, or receiver error respectively |
| 10 Credit | Stream ID | Little-endian `u32` returned credit |
| 11 Ping, 12 Pong | Zero or echoed ping timestamp | Empty |
| 13 Ctrl | Zero | Control payload selected by method |

Control methods are Hello (1), Accept (2), Reject (3), Announce (4), and
Bye (5). Hello and Accept carry the `KEEL-L01` magic (8-byte little-endian `u64`),
protocol version 1.0, process name, incarnation, announced services, and feature bits.
An invalid header, unexpected handshake phase, or malformed fixed-length
control frame can close the connection. An application value that fails
typed decoding yields `Codec` for that exchange.

See [delivery semantics](../../crates/keel-link/tests/semantics.rs),
[send readiness](../../crates/keel-link/tests/send_ready.rs), and
[connection faults](../../crates/keel-link/tests/faults.rs).
