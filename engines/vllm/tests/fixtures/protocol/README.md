# Keel engine protocol v1

These files are byte-for-byte copies from the Keel repository under
`crates/keel-engine-protocol/`.

- `schema/core_v1.json` (SHA-256 `00eec081ccfa90707a8c7440f73c3faeb0b33c2112976ccd9f179924873fb59d`)
- `tests/fixtures/golden_wire_v1.json`

Refresh both files together when the protocol changes. Run
`pytest tests/keel/ipc/test_wire.py` to verify the local vectors.
Set `KEEL_REPO_ROOT` to a Keel checkout to run the same checks against upstream.
