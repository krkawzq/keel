# Build Keel

The [Cargo workspace](../../Cargo.toml) contains the Rust crates under
`crates/` and shared benchmark utilities under `tools/keel-bench/`. Use a
Linux host with a current stable Rust compiler and Cargo supporting edition
2024 and resolver 3. Run commands from the workspace root.

## Select a target

```sh
cargo build --locked -p keel-models --bins
cargo build --locked -p keel-engine-mock
cargo build --locked --release -p keel-models --bin keel-deepseek-v41-serve
```

`keel-models` builds the serving binary and bundled helper binaries. The
standalone mock binary is useful for [subprocess tests](testing.md). The
serving binary embeds its own mock implementation and
[dashboard assets](../operations/monitoring.md). The Python engine has a
separate installation and build.

## Build without a bundled model

The default feature enables the bundled model adapter, its registration
helper, the bundled binaries, and the adapter-specific tests and benchmarks.
For a separate adapter, depend on `keel-models` with `default-features = false`.
The [custom components](adding-a-model.md) include the full serving stack.
For a standalone application, depend on `keel-serving` directly and add
the rendering and preprocessing crates used by your adapter. This path has
no dependency on `keel-models`.
To check the isolated build, select only this package so other workspace
members cannot enable the default feature.

```sh
cargo check --locked -p keel-models --no-default-features --all-targets
cargo test --locked -p keel-models --no-default-features
cargo build --locked -p keel-models --no-default-features --examples
```

## Native dependencies

The [transport manifest](../../crates/keel-transport/Cargo.toml) enables
`cuda` and `rdma` by default. The CUDA driver loads at runtime. Install libibverbs development headers and the matching runtime provider to use native RDMA.
For an isolated host-only build of the transport crate, use
`cargo build --locked -p keel-transport --no-default-features`. Other selected
packages can enable features through Cargo's dependency graph.

The [CUDA build script](../../crates/keel-cuda/build.rs) embeds PTX and
device-specific cubins for the paged kernels. It checks `NVCC`, CUDA toolkit
directories, and the executable search path. `NVCC_CCBIN` selects the host
compiler. The default virtual architecture is 80 and the default cubin
architecture is 90. Set `KEEL_CUDA_PTX_ARCH` and a comma-separated
`KEEL_CUDA_CUBIN_ARCHS` for other targets.

Without nvcc, or with `KEEL_CUDA_NO_KERNELS` set, a CPU build can still succeed.
Unset the variable and rebuild with the toolkit before testing kernel paths.
For network transfers, verify the active ports and the reported fabric
capabilities on each host.

### RDMA releases

Run `scripts/build-release.sh` to package the serving binaries. The script
requires both CUDA kernels and a native verbs build. See the
[RDMA guide](rdma.md) for dependencies, offline builds and verification.

## Document a change

Update the relevant page with the implementation. Use the [index](../README.md)
to find the owner of a topic. Put configuration defaults in the reference,
explain mechanisms in concepts or components, and keep protocol requirements
independent of one backend's support. When a change crosses process boundaries,
check the sender, receiver, failure path, and example exchange. Link to source
by repository-relative path. Test the smallest example that exercises the change.
