<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo/keel-logo-dark.svg">
  <img src="assets/logo/keel-logo.svg" alt="Keel" width="220">
</picture>

[![License](https://img.shields.io/badge/License-Apache_2.0-2F6EA8.svg)](LICENSE)
[![CI](https://github.com/krkawzq/keel/actions/workflows/ci.yml/badge.svg)](https://github.com/krkawzq/keel/actions/workflows/ci.yml)
[![Rust](https://img.shields.io/badge/Rust-Edition_2024-CE5634.svg)](Cargo.toml)
[![Platform](https://img.shields.io/badge/Platform-Linux-17384B.svg)](docs/getting-started/installation.md)

| **[Docs](docs/README.md)** | **[Highlights](docs/highlights/README.md)** | **[Architecture](#architecture)** | **[DeepSeek-V4.1 Instance](#reference-instance-deepseek-v41)** | **[Python SDK](python/README.md)** | **[Contributing](CONTRIBUTING.md)** |

# Keel

**A modular, component-based LLM serving framework in Rust.**

Where inference engines such as vLLM and SGLang bundle HTTP ingress, preprocessing, scheduling, KV caching, and GPU forward passes into a single execution stack, Keel separates each serving plane into independently embeddable Rust crates connected by explicit traits and a versioned local engine protocol ([Engine IPC v1](docs/protocols/engine-ipc.md)). You can pair Keel with unmodified vLLM or SGLang backends, swap individual policies and storage tiers, or assemble bespoke distributed topologies around custom step-level engines.

## Framework Highlights

- **[Unified prefix tree & multi-tier KV pool](docs/highlights/unified-prefix-tree-and-kv-pool.md)** — One compressed prefix/request tree (`keel-pages`) mounts up to 64 heterogeneous resource kinds (fixed KV pages, variable byte arenas, SWA/MSA/hybrid Host Frontiers, and decoupled billing history) across an acyclic `GPU → Host → L3` LRU-K chain with zero-timer idle expiry.
- **[Sub-second elastic P↔D & live request transfer](docs/highlights/elastic-pd-and-live-transfer.md)** — Separates scheduling loans, in-process VMM profile switching, and residency so replicas change roles without restarting; in-flight requests freeze at committed cuts, park or transfer directly, and continue streaming across nodes via `SEAL_WRITER` / `ATTACH_WRITER`.
- **[Zero-downtime live master handoff](docs/highlights/live-master-handoff.md)** — Transfers a live router/master (KV directory, multi-million-record usage history, QoS ledgers, active RDMA leases, and managed workers) to a successor process over authenticated TCP pre-copy and cumulative deltas, backed by cross-host OFD fenced authority (`keel-migrate`) without tearing down GPU workloads or active SSE streams.
- **[Request-level hybrid speculation orchestration](docs/highlights/hybrid-speculative-decoding.md)** — Combines per-request CPU suffix drafting with neural MTP drafting in mixed batches, Depth-2 scheduling overlap, survival-EMA adaptive width control, and width-cliff-aware routing.
- **[Preprocess pool, safe-boundary tokenization & portable state](docs/highlights/preprocess-pool-and-request-abstraction.md)** — Offloads statically audited non-prefix chunk tokenization (`SharedChunkStore`) and isolated CPU [`KCP1` grammar precompilation](docs/highlights/constrained-decoding-and-precompile.md) off GPU nodes; models execution cuts, grammars, parser rollback snapshots, and encoders as portable cross-node state.
- **[Low-jitter runtime, DMA fencing & deterministic replay](docs/highlights/low-jitter-runtime-and-fault-isolation.md)** — SMT-isolated loops, unified CPU permits spanning Rust lanes and external compilers, strict physical DMA quarantine, 3-tier single-replica self-healing with poison-pill guard, and live `Router` fault replay on CPU (`keel-sim`).

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/diagrams/keel-pd-architecture-dark.svg">
  <img src="assets/diagrams/keel-pd-architecture.svg" alt="Keel composable disaggregated serving architecture" width="100%">
</picture>

- **Control & streaming (`keel-link`)**: Gateways terminate OpenAI Chat Completions, OpenAI Responses, and Anthropic Messages, offload CPU prep to the **Preprocess Pool**, and submit jobs to the **Router** (QoS tiers, placement, elastic P↔D loans, unified request tree). Decode replicas stream directly back to the Gateway with movable writer handover.
- **Data fabric (`keel-transport`, `keel-rdma`, `keel-cuda`)**: KV pages, Host Frontiers, compiled `KCP1` grammars, token chunks, and media move peer-to-peer over multi-rail RDMA, CUDA/NVLink, or `io_uring` file tiers without proxying bytes through the Router.
- **Engine boundary ([Engine IPC v1](docs/protocols/engine-ipc.md))**: Replicas drive local backends over a Unix control socket and shared-memory rings in either request mode or step mode.

## Backend Support

| Capability | Step-Level Engines (e.g. [DeepSeek-V4.1](engines/vllm/README.md)) | [vLLM Native](python/README.md) (`python/`) | [SGLang Native](python/README.md) (`python/`) | [TensorRT-LLM](docs/development/implementing-an-engine.md) | [CPU Mock](crates/keel-engine-mock/) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Execution Mode** | Step-level IPC | Request-level IPC | Request-level IPC | External (IPC v1) | Step / Request IPC |
| **Upstream Patches** | Minimal overlay (`cumem_allocator`) | None | None | Planned | None |
| **Disaggregated P/D & RDMA Handoff** | ✅ | — | — | Planned | ✅¹ |
| **Elastic P↔D Role Switching & Live Transfer** | ✅ | — | — | Planned | ✅ |
| **Unified Multi-Tier Prefix & Frontier Cache** | ✅ | Engine-local | Engine-local | Planned | ✅ |
| **Hybrid Speculative & Constrained Decoding** | ✅ | — | — | Planned | ✅ |
| **OpenAI Chat / Responses & Anthropic Messages** | ✅ | ✅ | ✅ | Planned | ✅ |

¹ CPU Mock exercises disaggregated P/D, elastic moves, and transport scheduling over loopback or the `keel-transport/rdma-mock` software rail without GPUs.

## Reference Instance: DeepSeek-V4.1

Keel ships a native **DeepSeek-V4.1** serving implementation as an end-to-end reference instance (Sparse MLA, Engram, native NVFP4 KV cache & MoE on Hopper `sm_90a`, hybrid suffix+MTP speculation, and elastic VMM P/D), reaching **1,200+ tokens/s on H200 TP8 in code workloads**.

- **[DeepSeek-V4.1 Hopper Engine Highlights](docs/highlights/deepseek-v41-hopper-engine.md)** — Staggered `B1` NVFP4 packing, Swap-AB register-direct Sparse MLA, page-envelope Indexer pruning, `<5%` Depth-2 bubble, single-RTT NVLink TP sampling, fast loader, and TP-coordinated idle GC
- **[vLLM Overlay & Integration Guide](engines/vllm/README.md)** · **[Engine Docs](docs/engines/deepseek-v41-engine.md)** · **[Structured Decoding](docs/engines/deepseek-v41-constraints.md)** · **[Cache Arenas & Handoff](docs/engines/vllm-cache-and-handoff.md)**

## Documentation

| Category | Links |
| --- | --- |
| **Getting Started** | [Documentation Index](docs/README.md) · [Installation](docs/getting-started/installation.md) · [CPU Quickstart](docs/getting-started/quickstart.md) · [Distributed Serving](docs/getting-started/distributed-serving.md) |
| **Engineering Highlights** | [Highlights Index](docs/highlights/README.md) · [Hybrid Speculation](docs/highlights/hybrid-speculative-decoding.md) · [Unified Prefix Tree & KV Pool](docs/highlights/unified-prefix-tree-and-kv-pool.md) · [Elastic P/D](docs/highlights/elastic-pd-and-live-transfer.md) · [Live Master Handoff](docs/highlights/live-master-handoff.md) · [Constrained Decoding](docs/highlights/constrained-decoding-and-precompile.md) · [Preprocess & Portable State](docs/highlights/preprocess-pool-and-request-abstraction.md) · [DeepSeek-V4.1 Engine](docs/highlights/deepseek-v41-hopper-engine.md) · [Low-Jitter Runtime & Fault Isolation](docs/highlights/low-jitter-runtime-and-fault-isolation.md) |
| **Architecture & Design** | [System Overview](docs/architecture/overview.md) · [Request Lifecycle](docs/architecture/request-lifecycle.md) · [Engine Contract](docs/architecture/engine-contract.md) · [KV Cache](docs/architecture/kv-cache.md) · [Disaggregated Serving](docs/architecture/disaggregated-serving.md) · [Elastic P/D Design](docs/design/elastic-prefill-decode.md) · [Planned Master Handoff](docs/design/master-handoff.md) · [KV Eviction Policy](docs/design/kv-eviction-policy.md) · [Fault Tolerance](docs/architecture/fault-tolerance.md) |
| **Engines & Extension** | [Python Engine SDK](python/README.md) · [vLLM Overlay](engines/vllm/README.md) · [vLLM Runtime](docs/engines/vllm-runtime.md) · [Framework Boundaries](docs/development/framework-boundaries.md) · [Add a Model](docs/development/adding-a-model.md) · [Implement an Engine](docs/development/implementing-an-engine.md) |
| **Protocols & Contracts** | [Engine IPC v1](docs/protocols/engine-ipc.md) · [Capability Negotiation](docs/protocols/capability-negotiation.md) · [Engine Extensions](docs/protocols/engine-extensions.md) · [Cluster Control Plane](docs/protocols/control-plane.md) · [Master Migration](docs/protocols/master-migration.md) · [Telemetry](docs/protocols/telemetry.md) |
| **Operations & Reference** | [Deployment](docs/operations/deployment.md) · [Preflight](docs/operations/preflight.md) · [Master Handoff](docs/operations/master-handoff.md) · [Configuration](docs/reference/configuration.md) · [HTTP API](docs/reference/http-api.md) · [Admin API](docs/reference/admin-api.md) · [Metrics](docs/reference/metrics.md) · [Building](docs/development/building.md) · [Testing](docs/development/testing.md) |

## Contributing & License

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md).

Keel is licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for third-party notices.
