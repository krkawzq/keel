# SPDX-License-Identifier: Apache-2.0
"""Process entry point for a Keel request replica."""

import argparse
import json
import os
import signal

from .adapters.sglang import SglangRequestAdapter
from .adapters.vllm import VllmRequestAdapter
from .ipc.protocol import ENGINE_FD_ENV
from .runtime.coordinator import EngineCoordinator, SlaveConn, SlaveListener


def _terminate(signum, frame):
    raise SystemExit(0)


def main(argv=None):
    adapters = {"sglang": SglangRequestAdapter, "vllm": VllmRequestAdapter}
    parser = argparse.ArgumentParser(prog="keel-engine")
    parser.add_argument("--adapter", choices=adapters, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-id")
    parser.add_argument("--max-seqs", type=int, default=16)
    parser.add_argument(
        "--control-uds", "--uds", help="Listen on this Unix stream socket"
    )
    parser.add_argument(
        "--config-json",
        default="{}",
        help="JSON object with cache_scope and native_args",
    )
    args = parser.parse_args(argv)
    try:
        cfg = json.loads(args.config_json)
    except ValueError as exc:
        parser.error(str(exc))
    if not isinstance(cfg, dict) or cfg.keys() - {"cache_scope", "native_args"}:
        parser.error("expected an object containing only cache_scope and native_args")
    native = cfg.get("native_args", {})
    scope = cfg.get("cache_scope", "keel")
    if (
        not isinstance(native, dict)
        or not isinstance(scope, str)
        or not scope
        or not args.model_path
        or args.max_seqs <= 0
    ):
        parser.error("invalid native_args, cache_scope, model path or capacity")
    kwargs = dict(
        model_path=args.model_path,
        model_id=args.model_id,
        max_seqs=args.max_seqs,
        cache_scope=scope,
        native_args=native,
    )
    adapter = adapters[args.adapter]
    fd = os.environ.get(ENGINE_FD_ENV)
    if native.get("node_rank", 0) != 0:
        if args.control_uds is not None or fd is not None:
            parser.error("nonzero ranks cannot own an IPC endpoint")
        adapter.run_member(**kwargs)
        return 0
    if (fd is None) == (args.control_uds is None):
        parser.error(f"provide exactly one of --control-uds or {ENGINE_FD_ENV}")
    if fd is not None:
        os.set_inheritable(int(fd), False)
    listener = conn = engine = None
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        engine = adapter.from_kwargs(**kwargs)
        engine.load_weights()
        if args.control_uds is not None:
            listener = SlaveListener(args.control_uds)
            conn = listener.accept()
        else:
            conn = SlaveConn.from_env()
        EngineCoordinator(engine, conn).serve_forever()
    finally:
        signal.signal(signal.SIGTERM, previous)
        if listener is not None:
            listener.close()
        if conn is not None:
            conn.close()
        if engine is not None and conn is None:
            engine.shutdown(drain=False)
    return 0
