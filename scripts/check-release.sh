#!/usr/bin/env bash
# Check the packaged runtime through checksums and the system verbs runtime.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
release=$(realpath "${1:-$root/dist/keel}")
cd "$root"
# shellcheck source=scripts/release-env.sh
source "$release/env.sh"
for path in "$KEEL_SERVE_BIN" "$KEEL_ENGRAM_BIN"; do
    [[ -f "$path" ]] || { echo "Missing release file: $path" >&2; exit 1; }
done
uv run --offline --no-project --python 3.12 python - "$KEEL_RELEASE_DIR" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text())
for name, expected in manifest["files"].items():
    with (root / name).open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise SystemExit(f"Checksum mismatch: {name}")
print(f"Verified {len(manifest['files'])} release files", file=sys.stderr)
if not manifest["libibverbs"]:
    raise SystemExit("Missing libibverbs version")
PY
"$KEEL_SERVE_BIN" --help >/dev/null
ldd "$KEEL_SERVE_BIN" | grep -E 'libibverbs.so.*=> /'
