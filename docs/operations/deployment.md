# Plan a deployment

Use [all-in-one](../getting-started/quickstart.md) for a local serving stack.
Use [master and node processes](../getting-started/distributed-serving.md) for
centrally assigned workloads, node management, and observability. A dedicated
gateway lets HTTP capacity scale separately.

For RDMA deployments, use the same [versioned release](../development/rdma.md#use-a-package)
on each host and source its `env.sh` before starting the service.

## Map the network

| Traffic | Listener | Requirement |
| --- | --- | --- |
| Client requests | `gateway.bind` | Route requests here after `/ready` returns 200 |
| Membership and control | `cluster.link_listen` | Nodes and gateways dial the master's process name and Link address |
| Direct responses and preprocessing | Node and gateway Link endpoints | Advertise addresses reachable by the other processes |
| Region exchange | `transport_addr` | Configure the fabric separately for hosts that exchange KV or chunk data |
| Operations | `cluster.admin_bind` and optional `webui_bind` | Restrict access to the intended operators |

The [sample master](../getting-started/master.toml) and
[sample node](../getting-started/node.toml) files bind to the local machine. On
different hosts, assign each process a unique name and reachable address. A
wildcard listen address can accept connections, but peers need a routable
destination. For example, a node can set
`master = "master@tcp:10.0.0.10:19000"` and
`link_advertise = "tcp:10.0.0.11:19001"` with a matching listener on port 19001.
Supply a separate transport address on an interface reachable by the peers.

The default `loopback:` fabric is process-local. TCP control connectivity alone
does not establish a working cross-host memory path. Confirm that the
[transport backend](../components/transport.md) supports the memory types,
device topology, and network interfaces at both ends. Check the RDMA startup
report and test transfers before accepting split traffic.

## Assign work

1. Choose a replica layout for the deployment. Each service tier needs a
   compatible decode route. Allow for prefill capacity, image processing, and
   any required auxiliary host process.
2. Supply the same model assets wherever the checkpoint is opened. Use
   absolute paths visible to those processes. Check permissions for the
   interpreter, engine repository, weights, and local sockets.
3. Configure the master's role templates and each node's hardware inventory.
   Include explicit device IDs for GPU execution. Set `model.mock = false`
   and `model.dry_run = false` for real inference.
4. Start the master, then the nodes. Check assignment generation, lifecycle,
   replica roles, and capabilities through [administration](administration.md).
5. If running a separate gateway, give it a distinct `gateway_id` and Link
   process name. Point `cluster.master` at the router and match model ID, page
   size, and default tier. Disable the embedded gateway if it is unused.
6. Check `/ready` on each serving listener and send a representative request to
   each intended tier. Exercise a remote handoff separately from a local hybrid
   continuation.

Keep the Rust processes on a common build. Use
[capability negotiation](../protocols/capability-negotiation.md) to establish
which optional engine features can run. See the [configuration recipe](configuration.md)
for an example of tier placement.
