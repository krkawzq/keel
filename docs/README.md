# Keel Documentation

Keel coordinates language model inference from HTTP ingress through prompt
preparation, cluster placement, multi-tier KV management, local batch
execution, and streamed delivery. Start with the
[system architecture overview](architecture/overview.md) for a map of processes
and boundaries.

## Reading Paths

| Goal | Recommended path |
| --- | --- |
| Explore Keel's key engineering highlights | [Engineering Highlights](highlights/README.md) — hybrid speculation, unified prefix tree, elastic P/D, live master handoff, constrained precompile, Hopper NVFP4 engine, and anti-jitter runtime |
| Try Keel without a GPU | [Installation](getting-started/installation.md) → [CPU Quickstart](getting-started/quickstart.md) → [Managed Node](getting-started/distributed-serving.md) |
| Deploy DeepSeek-V4.1 on Hopper GPUs | [vLLM Engine Integration](../engines/vllm/README.md) → [RDMA Release Build](development/rdma.md) → [Deployment](operations/deployment.md) → [Preflight](operations/preflight.md) |
| Connect unmodified vLLM or SGLang | [Python Engine SDK](../python/README.md) → [Engine IPC v1](protocols/engine-ipc.md) |
| Trace one generation end to end | [Request Lifecycle](architecture/request-lifecycle.md) → [Execution Model](architecture/execution-model.md) → [Streaming](concepts/streaming.md) |
| Operate a production cluster | [Deployment](operations/deployment.md) → [Service Tiers](operations/configuration.md) → [Monitoring](operations/monitoring.md) → [Observability](operations/observability.md) |
| Embed or extend Keel | [Framework Boundaries](development/framework-boundaries.md) → [Add a Model](development/adding-a-model.md) → [Implement an Engine](development/implementing-an-engine.md) |

## Engineering Highlights

Deep dives into mechanisms Keel implements end to end beyond standard serving stacks:

- [Engineering Highlights Index](highlights/README.md) — overview map of system and kernel highlights.
- [Hybrid Speculative Decoding & Depth-2 Pipelining](highlights/hybrid-speculative-decoding.md) — CPU suffix + neural hybrid drafting, `FusedSpec`, Depth-2 overlap (`<5%` bubble), and GPU confidence-driven ragged Verify.
- [Unified Prefix Tree, Multi-Tier LRU Chain & Resource Attachment](highlights/unified-prefix-tree-and-kv-pool.md) — heterogeneous `KindId` resource mounting, multi-tier LRU chain, SWA/MSA/Frontier restore, and decoupled physical vs. billing history.
- [Sub-Second Elastic P/D & Live Request Transfer](highlights/elastic-pd-and-live-transfer.md) — CUDA VMM role residency (zero redundant resident graphs), segmented GPU KV extents, live mid-generation transfer, and HTTP/SSE writer handover.
- [Zero-Downtime Live Master Handoff](highlights/live-master-handoff.md) — cross-host OFD fenced authority (`keel-migrate`), authenticated TCP pre-copy & cumulative KV/history deltas, live worker session rebinding without GPU teardown, and gateway cutover/forwarding.
- [Constrained Decoding, Precompile Pool & Mathematical Pruning](highlights/constrained-decoding-and-precompile.md) — off-GPU `KCP1` precompile pool, ahead-of-time schema pruning into GPU CSR `Plan`s, zero-sync Depth-2 constrained speculation, and `SharedVerifyGrammarArena`.
- [Preprocessing Pool, Safe-Boundary Tokenization & Portable Request State](highlights/preprocess-pool-and-request-abstraction.md) — decoupled preprocessing workers, statically audited non-prefix chunked tokenization with guarded-RDMA `SharedChunkStore`, and portable request resources.
- [DeepSeek-V4.1 Hopper (`sm_90a`) Engine](highlights/deepseek-v41-hopper-engine.md) — native NVFP4 KV/MoE via staggered `B1` bit-packing, Swap-AB register-direct Sparse MLA, page-envelope Lightning Indexer pruning, single-RTT NVLink TP sampling, fast loader, and TP-coordinated idle GC.
- [Low-Jitter Rust Runtime, DMA Fencing & Deterministic Verification](highlights/low-jitter-runtime-and-fault-isolation.md) — anti-jitter runtime/transport/thread-pool stack, physical DMA fencing, 3-tier single-replica self-healing with poison-pill guard, and live Router replay.

## Architecture & Design

- [System architecture](architecture/overview.md) — process topology, trust domains, and transport boundaries.
- [Request lifecycle](architecture/request-lifecycle.md) — end-to-end flow for a streaming multimodal request with prefix reuse.
- [Execution model](architecture/execution-model.md) — host workers, replicas, and multi-rank execution groups.
- [Engine integration contract](architecture/engine-contract.md) — request vs. step runtimes, KV ownership, placement, and handoff.
- [Scheduling](architecture/scheduling.md) — two-level admission, placement, and lease allocation.
- [Node management](architecture/node-management.md) — membership, maintenance barriers, retirement, and external controller integration.
- [Planned master handoff](design/master-handoff.md) — transferring a live cluster to a successor master before rolling workers.
- [Two-cluster rollout](design/two-cluster-rollout.md) — fallback rollout strategy for incompatible releases.
- [KV cache](architecture/kv-cache.md) — cluster-wide page directory, memory tiers, and peer transfers.
- [KV eviction policy](design/kv-eviction-policy.md) — admission and tier-skipping rules for LRU eviction.
- [Disaggregated serving](architecture/disaggregated-serving.md) — lookahead and queued prefill-to-decode KV handoff.
- [Elastic prefill and decode](design/elastic-prefill-decode.md) — symmetric profile activation, live request transfer, and reversible capacity loans.
- [Fault tolerance](architecture/fault-tolerance.md) — cancellation propagation, recovery, and failure isolation.

## Concepts

| Stage | Topics |
| --- | --- |
| Prompt preparation | [Request normalization](concepts/request-normalization.md), [rendering](concepts/rendering.md), [tokenization](concepts/tokenization.md), [multimodal processing](concepts/multimodal-processing.md) |
| Reuse & multi-tenancy | [Prefix caching](concepts/prefix-caching.md), [quality of service](concepts/quality-of-service.md) |
| Generation & output | [Speculative decoding](concepts/speculative-decoding.md), [inference & QoS handoff](development/inference-qos-handoff.md), [streaming](concepts/streaming.md) |

## Components

Every guide maps directly to crates in the [Cargo workspace](../Cargo.toml):

| Guide | Crates | Responsibility |
| --- | --- | --- |
| [Gateway](components/gateway.md) | `keel-gateway`, `keel-preprocess`, `keel-protocol`, `keel-response` | HTTP/1.1 serving, prompt preparation, API translation, and SSE/JSON framing |
| [Router](components/router.md) | `keel-router`, `keel-scheduling` | Global cluster inventory, placement, and shared scheduling primitives |
| [QoS policies](components/qos.md) | `keel-qos` | Service tiers, admission control, weighted sharing, and capacity planning |
| [Service assembly](development/adding-a-model.md#3-assemble-a-serving-path) | `keel-serving` | Deployment profiles, launcher lifecycle, live settings, and embedded dashboard |
| [Master migration](design/master-handoff.md) | `keel-migrate`, `keel-file-lock` | Cross-host OFD fenced authority, authenticated migration transport, and handoff state envelope |
| [Response accounting](components/accounting.md) | `keel-accounting`, `keel-billing` | Scoped response history, retention, and billing snapshots |
| [Node](components/node.md) | `keel-node`, `keel-stream` | Replica lifecycle, peer KV handoff orchestration, and token streams |
| [Constrained decoding](components/constraints.md) | `keel-constraints` | Schema admission, portable grammar declarations, compilation, and mask cursors |
| [Engine](components/engine.md) | `keel-engine`, `keel-engine-protocol`, `keel-engine-mock` | Local batching, Engine IPC v1 client, and built-in CPU mock engine |
| [Page directory](components/pages.md) | `keel-pages` | Page keys, slots, leases, migration state, and accounting |
| [Runtime](components/runtime.md) | `keel-runtime` | Linux event loops, timers, and cooperative service lifecycle |
| [Thread pool](components/thread-pool.md) | `keel-multithread` | Bounded CPU worker scheduling |
| [Link](components/link.md) | `keel-link` | Control-plane RPCs and multiplexed streams |
| [Transport](components/transport.md) | `keel-transport`, `keel-cuda`, `keel-rdma` | Registered memory, file I/O, CUDA copies, and RDMA peer transfers |
| [Model adapters](development/adding-a-model.md) | `keel-models`, `keel-render`, `keel-tokenize`, `keel-media` | Model adapters (including DeepSeek-V4.1 & Engram), rendering, tokenization, media |
| [Observability & history](operations/observability.md) | `keel-observability`, `keel-telemetry`, `keel-history` | Bounded observation queues, Link/OTLP telemetry forwarding, and ClickHouse/spool request history |
| [Offline simulation](components/simulation.md) | `keel-sim` | Discrete-event scheduling experiments |
| [Benchmarks](development/benchmarking.md) | `keel-bench` (`tools/keel-bench`) | Shared CLI and percentile statistics for Cargo benchmark targets |

## Engines & Protocols

- [vLLM Engine Integration](../engines/vllm/README.md) — overlay, upstream `v0.34.0` patches, and build/setup guide for Hopper (`sm_90a`) GPUs.
- [vLLM Worker Runtime](engines/vllm-runtime.md) — `vllm.keel` process model, `EngineDescriptor` registration, ring/eventfd loop, TP SWMR lifecycle, and runtime tuning.
- [vLLM Cache Arenas & Handoff](engines/vllm-cache-and-handoff.md) — fixed and byte-arena KV addressing, CUDA VMM, sealed host memfd, packed SWA storage, elastic moves, and frontier snapshots.
- [DeepSeek-V4.1 Hopper Engine](engines/deepseek-v41-engine.md) — step capability markers, SM90a native C++/CUDA subsystems, adaptive Verify, and CUDA Graph capture/replay.
- [DeepSeek-V4.1 Structured Decoding](engines/deepseek-v41-constraints.md) — JSON and native DSML tool plans, pooled `precompile` (`KCP1`), `compiled_v1` locators, migration, and `VerifyMaskRing`.
- [Python Engine SDK](../python/README.md) — standalone zero-patch SDK for upstream vLLM and SGLang.
- [Cluster control protocol](protocols/control-plane.md) — message contracts among Keel Rust services.
- [Master migration protocol](protocols/master-migration.md) — ordered handoff envelope, compatibility rules, and commit barriers.
- [Master migration transport](protocols/migration-transport.md) — authenticated TCP framing and resume/retry boundaries.
- [DeepSeek-V4.1 migration profile](protocols/deepseek-v41-migration.md) — state section inventory and non-transfer rules for DeepSeek-V4.1 masters.
- [Engine IPC v1](protocols/engine-ipc.md) — Unix socket control frames, shared-memory rings, and C/Rust/Python schema generation.
- [Capability negotiation](protocols/capability-negotiation.md) — offer/plan/receipt handshake, memory budgets, and bindings.
- [Engine extensions](protocols/engine-extensions.md) — extension descriptors, record layouts, and validation.
- [Telemetry forwarding](protocols/telemetry.md) — OTLP/history collector admission and backpressure.

## Operations & Reference

| Task | Operational Guide | Reference |
| --- | --- | --- |
| Transfer a running cluster | [Master handoff](operations/master-handoff.md) | [Master authority](operations/master-authority.md) · [Gateway handoff](operations/gateway-handoff.md) |
| Validate a release | [Launch preflight](operations/preflight.md) | [Serving soak](development/serving-soak.md) |
| Deploy a cluster | [Deployment](operations/deployment.md) | [CLI](reference/cli.md) |
| Configure tiers & budgets | [Service tiers](operations/configuration.md) | [Configuration](reference/configuration.md) |
| Monitor & trace requests | [Monitoring](operations/monitoring.md) · [Observability](operations/observability.md) | [Metrics](reference/metrics.md) · [History storage](reference/history.md) |
| Update settings online | [Runtime configuration](operations/runtime-configuration.md) | [Admin HTTP API](reference/admin-api.md) |
| Manage cluster capacity | [Administration](operations/administration.md) | [Admin HTTP API](reference/admin-api.md) · [Hooks](reference/hooks.md) |
| Debug a request | [Troubleshooting](operations/troubleshooting.md) | [Inference HTTP API](reference/http-api.md) |
| Tune & benchmark | [Performance tuning](operations/performance-tuning.md) | [Benchmarks](development/benchmarking.md) · [Observability benchmark](development/observability-benchmark.md) |

## Development

- [Building Keel](development/building.md) — Rust workspace builds, CUDA kernels, and optional features.
- [Native RDMA builds](development/rdma.md) — linking against system `libibverbs` and assembling release bundles.
- [Testing](development/testing.md) — CPU unit tests, mock integration suites, Python IPC tests, and GPU verification.
- [Framework boundaries](development/framework-boundaries.md) — architectural invariants for keeping crates embeddable.
- [Adding a model](development/adding-a-model.md) and [Implementing an engine](development/implementing-an-engine.md) — extension contracts and examples.
