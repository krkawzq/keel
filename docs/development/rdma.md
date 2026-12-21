# Native RDMA

Use [keel-rdma](../../crates/keel-rdma/src/lib.rs) for registered memory
and reliable connected verbs queues. The [transport adapter](../components/transport.md#network-connections-and-recovery)
owns scheduling, connection negotiation, GPU dependencies, retries of
connection setup and the lifetime of transfer buffers.

## Build

Install a C compiler, rdma-core development headers with
`ibv_reg_dmabuf_mr`, libibverbs, the provider for the NIC, pkg-config and
binutils. CUDA releases also need the [CUDA toolkit](building.md#native-dependencies).
When the headers are absent a development build reports native RDMA as
unavailable. Set `KEEL_REQUIRE_VERBS=1` to require the headers when compiling
the verbs feature. Production packaging requires native support.

```sh
scripts/build-release.sh --offline
scripts/check-release.sh dist/keel
```

## Use a package

Each immutable directory contains the two binaries, `env.sh`, license,
notice and a checksum manifest. The `dist/keel` symlink selects a complete
package. Source its `env.sh` to select the binaries. Each runtime host
provides libibverbs and its device providers. Verify access to
`/dev/infiniband/uverbs*`, the registered-memory limit and port reachability.

Use the same transport protocol on all peers. Update the network settings
in [master, node and gateway configurations](../reference/configuration.md#network-kv-transfers)
together. Use `enable_rdma`, `rdma_nics`, `--enable-rdma` and `--rdma-nics`.
An empty enabled list or `auto` selects fast physical NICs. Explicit names
must all open. The adapter uses port 1 and prefers an IPv4-mapped RoCE v2
GID. Embedders can override the source index with `RdmaConfig::gid_index`.
Use separate trust domains for unrelated traffic. Exported addresses and
remote keys authorize DMA. Restrict control connections to trusted peers.

Host staging needs registered DRAM. Direct GPU transfers additionally need
GPU mappings supported by DMA-BUF or peer memory. Validate actual imported
VMM registration and reads and writes before admitting GPU traffic.
Registration diagnostics include device ordinal, byte length, CUDA or
DMA-BUF status and the peer-memory provider error. An imported IPC alias
may lack direct access even when the original allocation supports it.

## CPU checks

The `rdma-mock` feature permits explicitly named `mock` rails for tests.
They move bounded host byte ranges over the control connection, including
between processes. Automatic NIC selection never enables them. They test
software scheduling, region ownership, cancellation and error handling.
They do not exercise hardware, CQ progress, GPU mappings or link speed.

```sh
cargo test --locked -p keel-rdma
cargo test --locked -p keel-transport --features rdma-mock
cargo build --locked -p keel-engine-mock
export KEEL_ENGINE_MOCK_BIN="${CARGO_TARGET_DIR:-target}/debug/keel-engine-mock"
KEEL_REQUIRE_RDMA=1 KEEL_TEST_NICS=mock cargo test --locked -p keel-models \
  --features keel-transport/rdma-mock --test serving_e2e \
  deepseek_v41_full_http_to_sse_pd_stack_with_mock_engines -- --nocapture
KEEL_REQUIRE_RDMA=1 KEEL_TEST_NICS=mock cargo test --locked -p keel-node \
  --features keel-transport/rdma-mock --test agent_lifecycle
```

Use an [O_DIRECT-capable test directory](testing.md#cpu-checks).

## Hardware checks

On an isolated machine with real devices run the network tests with
`KEEL_REQUIRE_RDMA=1 KEEL_TEST_NICS=mlx5_0,mlx5_1` and no simulator feature.
Add `KEEL_TEST_GPU=1` with two visible GPUs. Select the actual port names.
Run the [two-host benchmark](benchmarking.md) with matching NIC lists and
`--check-only` for host data. Then exercise GPU transfers, imported VMM
and rail recovery using [the benchmark options](../../crates/keel-transport/benches/network.rs).
Use `--owned-vmm` on both hosts to require direct registration. The multi-GPU
check asserts zero staging and registration failures in that mode. Add
`--reconnects 24` on the client to cycle control sessions, reject stale handles
and compare bytes through fresh registrations before measuring.
Verify bytes in both directions and observe failure and fresh queue
creation before using a recovered rail for production.
