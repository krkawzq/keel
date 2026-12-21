# Migration transport over TCP

[Channel](../../crates/keel-migrate/src/transport.rs) carries opaque byte
messages for the [master migration protocol](master-migration.md). Run it on
a dedicated host thread. The listener owner limits incoming connections and
the wait for a socket. The host supplies a nonzero 128-bit session identifier
(the cluster ID) and a random 32-byte key provisioned privately to the two
masters. Never use a password or log the key or state. This pre-shared-key
protocol provides no forward secrecy. Rotate keys outside a transfer.

## Host integration

1. One host calls `Channel::connect(addr, session, &secret, limits)`. Its peer
   passes an accepted TCP stream to `Channel::accept(stream, session, &secret,
   limits)`. Either host may initiate a message after the handshake.
2. Pair each `send(&bytes)` with `recv()` on the other host. Two simultaneous
   sends violate the protocol. The host owns message types and exact decoding.
   Compare the envelope, model offer, attempt and epochs inside the channel
   before accepting state. Bind subsequent exchanges to this transfer.
3. Check `max_bytes()` before encoding large frames. The smaller peer cap
   applies, with a default of 64 MiB per message. TCP backpressure and one
   outstanding message bound the sender. Each endpoint uses one 256 KiB
   record buffer plus a tag. The receiver reserves one complete message after
   validating its header. The host separately bounds decoding, retained log,
   queued batches and shadow state.
4. A successful send establishes transport receipt only. Use application
   responses to report contiguous staging, application and preparation. Keep
   authority decisions and participant fencing independent of the channel.

The default timeout is 30 seconds per handshake or complete message including
receipt. Each socket operation uses the remaining budget. Hosts can use a
short handshake timeout and call `set_message_timeout` after admission for
longer copies. `limit_until` establishes a phase deadline across messages
and reconnects. Changing the message timeout preserves this cap. Install
the next phase deadline explicitly when changing phases.

A supervisor can retain a `cancellation_handle()` after the handshake and
call `cancel()` to interrupt socket I/O on its owner thread. This handle
permits only shutdown. It never prolongs the session or cancels a later
connection. Replace it after reconnect. Cancellation does not preempt
computation, reverse a durable decision or establish whether a message
arrived. Keep the handshake and listener wait bounded separately.

## Record format, version 1

Integers use big-endian encoding. The record implementation uses
[`ring`](../../crates/keel-migrate/src/transport/records.rs). Both endpoints
write a fresh 32-byte random challenge and read the peer challenge. The
transcript is SHA-256 over the concatenation of ASCII `keel-migrate/tcp/1`,
a 32-byte binding, the client challenge and the server challenge. The binding
is initially zero and equals the original transcript digest on reconnect.

HKDF-SHA256 extracts the shared secret using the session ID as salt and
expands separate ChaCha20-Poly1305 keys using the transcript digest followed
by ASCII `client to server` or `server to client` as info. Each direction
starts at record one on each socket. A nonce consists of four zero bytes
and the 64-bit record counter. The one-byte expected kind is associated
data. Each ciphertext includes a trailing 16-byte authentication tag.
The receiver derives the exact record size and kind from its protocol state.

| Kind | Plaintext |
| --- | --- |
| 1, hello | Local byte cap (u64) followed by the last complete inbound header, initially 48 zero bytes. Both endpoints exchange and authenticate this record before returning a channel. |
| 2, header | Per-direction message number (u64 starting at one), total length (u64), SHA-256 of the entire plaintext (32 bytes). |
| 3, chunk | Consecutive 256 KiB fragments, with the final fragment sized to the exact remainder. No chunks for an empty message. |
| 4, receipt | Echo of the header after validating all chunks and the complete digest. |

## Broken connections

An I/O or record error drops the socket. Discard incomplete messages. Abort
on authentication, sequence, digest or state conflicts. For a transient
disconnect, both hosts can keep their original channels and use
`reconnect(addr)` and `reaccept(stream)`. Fresh directional keys are bound
to the original connection. Each host checks the peer receipt against its
last successful send and its single outstanding send.

| Resume result | Host action |
| --- | --- |
| `Continue` | Continue from the current position, retrying any interrupted receive. |
| `Resend` | Send the retained message again from the beginning. A different digest or length is rejected. |
| `Delivered` | Advance past the outstanding send. The peer already received it and reported its receipt during reconnection. |

These cursors are volatile. A new channel cannot resume a lost channel.
If either host loses its state, consult the durable decision and use the
[recovery rules](master-migration.md#commit-clocks-and-recovery). A disconnect
or timeout grants no right to take over or resume writing.
