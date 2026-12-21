# System architecture

Keel serves language models through a common HTTP frontend. It separates
placement across a cluster from the repeated work of running a model step.
This lets a replica build its next batch without a round trip to the router.

```mermaid
flowchart LR
    Client -->|HTTP| G[Gateway]
    G <-->|Prompt and job| W[Preprocessing worker]
    G -->|Submit job| R[Router]
    R <-->|Admission and progress| P[Prefill node]
    R <-->|Binding and progress| D[Decode node]
    P -->|KV and handoff state| D
    D -->|Response frames| G
    G -->|JSON or SSE| Client
```

The diagram shows a split deployment. A hybrid replica can perform both stages
locally. The gateway and preprocessing workers can also run in the master
process. These choices change the number of network crossings while preserving
the same decisions about request placement and execution.

## Where state lives

| Scope | Owner | State |
| --- | --- | --- |
| HTTP connection | [Gateway](../components/gateway.md) | Request identity, response waiter, cancellation, and socket writes |
| Prompt preparation | [Preprocessing worker](../concepts/tokenization.md) | Compressed media, tokenization chunks, and model adaptation |
| Cluster | [Router](../components/router.md) | Node membership, queues, service tiers, cache directory, and leases |
| Node | [Node master](../components/node.md) | Memory mappings, transfers, local replicas, and output streams |
| Execution group | [Coordinator and members](execution-model.md#replicas-and-execution-groups) | Physical rank placement, execution epoch and collective participation |
| Replica | [Rust wrapper](../components/engine.md) | Sequence slots, dependencies, batch policy, and outstanding tickets |
| Engine | [Local backend](../protocols/engine-ipc.md) | Device work, sampling, execution workspaces, and rank coordination |

The **cluster master** hosts the router. A **node master** is a Rust object
inside a node. In the engine protocol, **master** refers to the local Rust
client of the engine. A **worker** in scheduling discussions is a logical
replica with its backend. A preprocessing worker handles input on the host.

## Three communication paths

1. [Link](../components/link.md) carries typed control messages, RPCs, and
   streams between endpoints. It can deliver locally or through Unix or TCP
   sockets. The [control plane](../protocols/control-plane.md) builds on Link.
2. [Transport](../components/transport.md) copies byte ranges between
   registered regions. The router tracks logical ownership and sends the
   information needed for a transfer. It never proxies the KV payload.
3. [Engine IPC](../protocols/engine-ipc.md) binds a wrapper to its local engine.
   A Unix socket carries setup and descriptors. Shared rings carry submissions
   and completions.

For a chronological view follow [one request](request-lifecycle.md). For the
thread and process boundaries see the [execution model](execution-model.md).
The [documentation index](../README.md) has separate paths for operators and
backend developers.
