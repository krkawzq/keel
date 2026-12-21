# Contributing to Keel

Thank you for your interest in contributing to Keel! We welcome bug reports,
documentation improvements, model adapters, engine integrations, and core
runtime contributions.

## Before you start

1. Read [Framework boundaries](docs/development/framework-boundaries.md) so new
   capabilities preserve crate embeddability and clear protocol contracts.
2. Read [Building Keel](docs/development/building.md) and
   [Testing](docs/development/testing.md) for local toolchain setup and test
   suites.
3. For larger architectural changes, open an issue first to align on the design
   and protocol boundaries.

## Development workflow

1. Fork the repository and create a topic branch from `main`.
2. Keep changes focused and modular. Model-specific constants, wire records,
   and relays belong in model adapters (`crates/keel-models/`), not in core
   scheduler or transport crates.
3. Update the relevant English documentation under `docs/` in the same pull
   request whenever behavior, defaults, CLI options, HTTP/Admin APIs, metrics,
   or wire formats change.
4. If you modify `crates/keel-engine-protocol/schema/core_v1.json`, regenerate
   and verify all generated bindings:

   ```sh
   python3 crates/keel-engine-protocol/scripts/gen_schema.py
   python3 crates/keel-engine-protocol/scripts/gen_schema.py --check
   ```

5. If you modify `engines/vllm/patches/`, verify that patches apply cleanly to
   a pinned upstream vLLM `v0.34.0` checkout using
   `engines/vllm/apply.sh --vllm-dir /path/to/vllm --check`.

## Running checks locally

Run the checks relevant to your change before opening a pull request:

```sh
# Rust formatting and core CPU tests
cargo fmt --all -- --check
cargo test --locked -p keel-engine-protocol -p keel-scheduling -p keel-sim

# Engine IPC schema parity across Rust, C header, python/, and engines/vllm/
python3 crates/keel-engine-protocol/scripts/gen_schema.py --check

# Python SDK CPU tests
PYTHONPATH=python pytest python/tests/test_protocol_v1.py python/tests/test_sglang_adapter.py
```

In your pull request description, state clearly which checks ran and distinguish
between CPU mock, `--dry-run`, and GPU hardware verification.

## License

By contributing to Keel, you agree that your contributions will be licensed
under the [Apache License, Version 2.0](LICENSE).
