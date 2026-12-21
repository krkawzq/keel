#!/usr/bin/env bash
# Source from Bash to pin serving binaries to one immutable release.
KEEL_RELEASE_DIR="$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || return 1
export KEEL_RELEASE_DIR
export KEEL_SERVE_BIN="$KEEL_RELEASE_DIR/bin/keel-deepseek-v41-serve"
export KEEL_ENGRAM_BIN="$KEEL_RELEASE_DIR/bin/keel-engram-host"
