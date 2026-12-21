# SPDX-License-Identifier: Apache-2.0
"""Native XGrammar entry points for isolated CPU compiler processes."""

import json
import os
import resource
import signal
import sys
from contextlib import contextmanager
from pathlib import Path


def address_limit(extra):
    pages = int(Path("/proc/self/statm").read_text().split()[0])
    limit = pages * os.sysconf("SC_PAGE_SIZE") + extra
    soft, _ = resource.getrlimit(resource.RLIMIT_AS)
    return limit if soft == resource.RLIM_INFINITY else min(limit, soft)


@contextmanager
def native_budget():
    """Only a serial, disposable compiler process may own this deadline."""
    limits = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (address_limit(512 << 20), limits[1]))
    signal.alarm(3)
    try:
        yield
    finally:
        signal.alarm(0)
        resource.setrlimit(resource.RLIMIT_AS, limits)


def compile_serialized(info, kind, payload):
    import xgrammar as xgr

    compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
    try:
        grammar = getattr(compiler, "compile_" + kind)(payload)
    except (ValueError, RuntimeError) as exc:
        # Native parser and execution failures can both surface as RuntimeError.
        if isinstance(exc, RuntimeError) and not any(
            marker in str(exc)
            for marker in (
                "Regex parsing error",
                "EBNF parser error",
                "Invalid structural tag error",
                "JSON schema parsing error",
            )
        ):
            raise
        return None
    if grammar.memory_size_bytes > 64 << 20:
        raise RuntimeError("oversized XGrammar")
    result = grammar.serialize_json().encode()
    if len(result) > 64 << 20:
        raise RuntimeError("oversized XGrammar")
    return result


def main():
    import xgrammar as xgr

    kind, payload, tokenizer = json.load(sys.stdin)
    info = xgr.TokenizerInfo.deserialize_json(tokenizer)
    with native_budget():
        result = compile_serialized(info, kind, payload)
    if result is None:
        sys.stdout.buffer.write(b"invalid")
        return 2
    sys.stdout.buffer.write(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
