# Working on Keel

Keel is an Apache-2.0 Rust workspace and engine stack for distributed language
model serving. The gateway handles HTTP, the router places requests and manages
multi-tier KV leases, and each node drives local replicas over Engine IPC v1.
Model integrations and serving binaries live in
[crates/keel-models](crates/keel-models/src/), the zero-patch Python SDK lives
in [python](python/), and the Hopper-optimized vLLM overlay and patches live in
[engines/vllm](engines/vllm/).

## Project map

Start with the [documentation index](docs/README.md) and the workspace manifest
in [Cargo.toml](Cargo.toml).

- `docs/getting-started/` and `docs/operations/` cover installation, quickstarts,
  and cluster operations.
- `docs/architecture/`, `docs/concepts/`, `docs/design/`, and `docs/components/`
  document system boundaries, algorithms, and individual crates.
- `docs/protocols/` and `docs/reference/` define wire contracts, CLI flags,
  configuration schemas, HTTP/Admin APIs, and metrics.
- `docs/development/` covers building, RDMA packaging, testing, benchmarking,
  and extension points.
- `engines/vllm/` packages the `vllm.keel` engine overlay, minimal patches
  against upstream vLLM `v0.34.0`, and DeepSeek-V4.1 SM90a CUDA kernels.

## Keep components embeddable

Read [Framework boundaries](docs/development/framework-boundaries.md) before
adding a capability or optimizing a hot path. Keep model names, vendor records,
checkpoint constants, and private relay protocols inside model adapters. Use
the same declared contracts for built-in and external components. Review local
admission, router admission, retry, and replacement together. Keep process
signals, exit codes, and CLI options in the launcher.

## Keep protocols and documentation in sync

Update the relevant English documentation **in the same change** whenever
behavior, defaults, interfaces, ownership, or operational procedures change.
When changing Engine IPC v1, regenerate and verify all generated outputs with:

```sh
python3 crates/keel-engine-protocol/scripts/gen_schema.py
python3 crates/keel-engine-protocol/scripts/gen_schema.py --check
```

This checks the Rust constants, C header (`keel_engine_ipc.h`), standalone
Python SDK (`python/keel_engine/ipc/schema_constants.py`), and embedded vLLM
overlay (`engines/vllm/keel/ipc/schema_constants.py`) together.

Follow [Building Keel](docs/development/building.md) and
[Testing](docs/development/testing.md). Run the checks relevant to your change
and clearly distinguish CPU mock, dry-run, and GPU hardware results.
