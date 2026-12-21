# Engineering Highlights

Standard LLM serving stacks handle the happy path well: single-model serving,
fixed-width speculation, flat GPU prefix caching, and process-restart scaling.
Production disaggregated serving breaks on the hard edges—mixed speculative
batches, heterogeneous recurrent/sliding-window state, live role transitions,
live control-plane replacement, grammar compilation stalls, RDMA memory-reuse
hazards, and Python/OS tail jitter.

These notes document the specific system and kernel techniques Keel implements
to close those gaps end to end. Each page explains the failure mode in
conventional stacks, Keel's mechanism, and where the implementation lives.

## Highlights map

| Area | Highlight | Core mechanisms |
| --- | --- | --- |
| Speculative decoding | [Hybrid Speculative Decoding & Depth-2 Pipelining](hybrid-speculative-decoding.md) | Request-level CPU suffix + neural Draft mixing, `FusedSpec` single-graph fast tier, systematic Depth-2 GPU overlap (`<5%` bubble), survival-EMA width control, and GPU confidence-driven ragged Verify. |
| Cache & state tree | [Unified Prefix Tree, Multi-Tier LRU Chain & Resource Attachment](unified-prefix-tree-and-kv-pool.md) | Single compressed prefix/request tree mounting heterogeneous `KindId` storage and metadata columns, acyclic multi-tier LRU chain (`Workspace → Host → L3`), SWA/MLA/Frontier restore contracts, and decoupled physical vs. billing history as an instance of the same tree abstraction. |
| Elastic P/D | [Sub-Second Elastic P/D & Live Request Transfer](elastic-pd-and-live-transfer.md) | CUDA VMM role residency with resilient OOM reload fallback and TP headroom gating, segmented GPU KV extents, live mid-generation request freeze/park/resume, cross-node HTTP/SSE writer handover, and striped early P→D push. |
| Live master handoff | [Zero-Downtime Live Master Handoff](live-master-handoff.md) | Cross-host Linux OFD fenced authority (`keel-migrate` + `keel-file-lock`), transcript-bound AEAD TCP transport with receipt recovery, 4 MiB sliced precopy + `KLPAGES\x04`/`KLPDIFF\x02` delta streaming, read-only ownership graph verification, live `keel-link` worker rebinding, and zero-drop HTTP forwarding + SSE drain. |
| Structured output | [Constrained Decoding, Precompile Pool & Mathematical Pruning](constrained-decoding-and-precompile.md) | Off-GPU `KCP1` compiler pool with Fabric distribution, ahead-of-time schema pruning into finite GPU CSR `Plan`s, zero-sync Depth-2 constrained speculation, C++20 native host VM with O(1) self-loop speculation, and TP zero-copy `SharedVerifyGrammarArena`. |
| Preprocess & state | [Preprocessing Pool, Safe-Boundary Tokenization & Portable Request State](preprocess-pool-and-request-abstraction.md) | Decoupled preprocessing workers, statically audited safe-boundary non-prefix chunked tokenization with guarded-RDMA `SharedChunkStore`, and portable `CheckpointManifest` + `OutputCheckpoint` request resource transfer across nodes. |
| Hopper engine | [DeepSeek-V4.1 Hopper (`sm_90a`) Engine](deepseek-v41-hopper-engine.md) | Native NVFP4 KV cache & MoE weights via staggered B1 bit-packing (halving KV HBM), Swap-AB register-direct Sparse MLA, hierarchical page-envelope Lightning Indexer pruning, single-RTT NVLink TP sampling, PDL + pinned draft ring, fast `mmap` safetensors loader, and TP-coordinated idle GC (`1200+` TPS on H200 TP8 code workloads). |
| Runtime & safety | [Low-Jitter Rust Runtime, DMA Fencing & Deterministic Verification](low-jitter-runtime-and-fault-isolation.md) | SMT-isolated event loops, shared CPU permits covering external compiler subprocesses, anti-jitter RDMA/CUDA transport, strict physical DMA fencing, 3-tier single-replica self-healing with poison-pill guard, and live Router replay in `keel-sim`. |

## Reading alongside the architecture docs

The highlight pages focus on engineering trade-offs and mechanisms. For
authoritative wire contracts, configuration schemas, and operational procedures,
refer to the [Documentation Index](../README.md).
