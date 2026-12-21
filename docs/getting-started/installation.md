# Install Keel

Keel targets **Linux** and requires a Rust toolchain supporting **edition 2024**,
Cargo, a native C/C++ linker, and system development headers for the locked
dependencies. The runtime uses Linux primitives including `epoll`, `eventfd`,
Unix domain sockets, and `memfd`. A standard CPU host is sufficient to build
and run the mock serving stack.

## Build the serving binary

From the repository root, build the flagship serving binary and inspect its
command-line interface:

```sh
cargo build --locked -p keel-models --bin keel-deepseek-v41-serve
./target/debug/keel-deepseek-v41-serve --help
./target/debug/keel-deepseek-v41-serve admin --help
```

Examples in this guide assume Cargo's default `target/` directory; substitute
your `CARGO_TARGET_DIR` if customized. For production deployments, build with
`--release` or assemble a versioned RDMA-linked release bundle via
[Native RDMA builds](../development/rdma.md). Build with
`-p keel-models --bins` (or `--bin keel-engram-host`) when you also need the
Engram host binary. See [Building Keel](../development/building.md) for CUDA
kernel compilation and standalone engine examples.

## Execution modes

Keel supports three execution modes so you can validate routing, protocol
wiring, and real GPU execution incrementally:

| Mode | Required inputs | What it verifies |
| --- | --- | --- |
| `--mock` | Serving binary only | HTTP framing, preprocessing, routing, two-level scheduling, and Engine IPC v1 against the built-in Rust mock |
| `--dry-run` | Python environment, patched vLLM checkout (`engines/vllm/`), and checkpoint metadata/tokenizer | Python engine startup, capability negotiation, and IPC integration without loading full weights |
| Model execution | Python engine environment, checkpoint weights, compatible GPUs, and optional Engram host | Full end-to-end generation on target hardware |

Use at most one of `--mock` or `--dry-run`, or omit both for real hardware
execution.

## Python engine backends

Building the Rust workspace does not install a Python inference engine:

- **DeepSeek-V4.1 & Elastic P/D on Hopper GPUs**: Apply the overlay and patches
  in [engines/vllm/README.md](../../engines/vllm/README.md) onto upstream vLLM
  `v0.34.0` using `engines/vllm/apply.sh`.
- **Generic upstream vLLM or SGLang (zero patches)**: Use the standalone SDK in
  [python/README.md](../../python/README.md).

## Next steps

- Follow the [CPU Quickstart](quickstart.md) to stream your first response without a GPU.
- Run a [Managed Node](distributed-serving.md) to exercise master/node registration, admin snapshots, and the embedded dashboard.
