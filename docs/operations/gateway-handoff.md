# Gateway handoff

The [master migration protocol](../protocols/master-migration.md) leaves existing
HTTP sockets and the response mux on A. The embedded gateway on B needs a distinct
process name and a disjoint range of gateway IDs, one per HTTP worker. The router
on B must import A's issuer seed, issued blocks and high-water marks, and rebind
each live owner to the corresponding endpoint and Link session on A. A second
claim on an ID with a live owner fails. A new process cannot reuse that owner's
block.

## Managed cutover

The serving controller enables forwarding on every embedded HTTP worker.
A and B need separate client-reachable HTTP listeners on a trusted network.
The authenticated hello includes B's actual bound address and port. For a
wildcard HTTP listener, the host uses the concrete advertised TCP Link IP.
A checks that B responds to health probes and is still in standby before
starting the transfer. The migration channel protects the negotiation.
The HTTP relay uses ordinary internal HTTP, including any application headers.
Keep these addresses private and stable until all predecessor proxies stop.

1. B calls `standby()` before starting probes. It stays unready and refuses
   direct inference until authorized. Keep upstream traffic on A.
2. A calls `pause()` and `prepare_redirect(router_b)` on each gate. The
   prepared router session and incarnation must still match at commit.
   A keeps accepting connections. New requests wait after their HTTP head,
   including on existing keep-alive sockets. Ordinary queued uploads stay
   under TCP backpressure. An upload already in progress may finish under
   its admission budget, then waits at the dispatch boundary. No request
   ID, preprocessing job or billing entry is created for a waiting request.
3. Wait for `quiescent()` on each gate. Preparations, submit replies, probes
   and writer checks must settle. Long-lived response writers continue
   streaming on A. Cancellations wait in order for the decision.
4. After durable abort and worker reconciliation, `resume()` releases held
   cancellations and wakes waiters for local dispatch. Never reopen on an
   uncertain decision. After durable commit, `redirect(router_b)` redirects
   writer control, watches and cancellations to the pinned session. B waits
   for all activation and replay markers before it opens its gates.
5. After B has request blocks and a usable route, A calls `forward_to()`.
   The HTTP workers relay queued and subsequent connections to B with
   independent, nonblocking reads and writes in both directions. Each
   direction yields after at most 256 KiB of writes. If an upload was
   buffered on A, it keeps A's admission permit until that body has been
   sent or discarded. Already submitted streams stay on their original
   response mux. A never retries a request
   after sending any bytes to B.
6. `drained()` covers A's original jobs and control obligations. Once these
   finish, A releases the Link session. HTTP forwarding continues until the
   operator signals shutdown. Switch upstream traffic to B first. A chain such as
   A → B → C requires B to remain reachable until traffic through A has
   stopped. Retire old proxies in order, starting with A.

Custom hosts that use the embedded HTTP handler must call
`enable_forwarding()` before serving to opt into the same queue and relay
contract. Provide one gate per worker and retain the old response loops.

## Capacity and diagnostics

Each pending connection holds a waiter on its HTTP worker. The queue is
bounded by `max_concurrent_requests` per worker and the listener connection
limit still applies. A full queue returns 429. The wait expires after 30 s
with 504. A failed upstream connection returns 502 after at most a 3 s
connect attempt. The successor applies its own normal admission policy.
Disconnections, shutdown and timeouts remove pending waiters. HTTP body
and write deadlines still apply. The relay observes client disconnects
even when the upload is waiting for a writable upstream socket. A client
FIN is indistinguishable from a disconnect at the HTTP boundary. Once
the tunnel is established, A propagates FIN to B for cancellation and
allows up to 250 ms to flush a response already in flight. Clients that
need a full response should keep their write side open. An early refusal
can overlap an upload, so the relay performs the bounded 64 KiB / 25 ms
drain used for direct rejections. After the server's shutdown drain
deadline, the event loop cancels outstanding connections even if it
continues serving other components. Probes to A's `/health` remain local.
A's `/ready` follows the successor once forwarding starts.

Read `handoff_phase`, `handoff_queued` and `handoff_forwarding` on the
local admin endpoint at `GET /admin/v1/runtime`. During `activating`, B has
verified the durable grant but is still waiting for replay. A retired
gateway may still be waiting for B when `handoff_forwarding` is false.
Admin operations stay local. A retired process cannot schedule work or change runtime settings.
