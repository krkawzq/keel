# SPDX-License-Identifier: Apache-2.0
"""Process entry point for a DeepSeek V4.1 preprocessing compiler lane."""

import argparse
import os
import resource
import signal
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--ready", action="store_true")
    args = parser.parse_args()

    # Reserve the reply channel before loading libraries that can log to fd 1.
    writer = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    from vllm.keel.runtime import xgrammar_worker
    from vllm.keel.runtime.compile_budget import CompileLimit
    from vllm.keel.runtime.constraint_pool import (
        pool_available,
        serve,
        xgrammar_available,
    )
    from vllm.keel.runtime.grammar import GrammarManager, _XCompiled, _xgrammar_info

    from .config import DeepSeekV41Config
    from .constraint_plan import Vocab
    from .schema_plan import CONSTRAINT_PLUGINS

    class CompilerLane(GrammarManager):
        def _compile_xgrammar(self, kind, payload):
            # The supervisor restarts this process on a native fault or alarm.
            info = _xgrammar_info(self.vocab.decoded_tokens, self.vocab.eos_id)
            try:
                with xgrammar_worker.native_budget():
                    raw = xgrammar_worker.compile_serialized(info, kind, payload)
                    if raw is not None:
                        return _XCompiled.from_serialized(self.vocab, raw)
            except RuntimeError as exc:
                if exc.args == ("oversized XGrammar",):
                    raise CompileLimit("oversized XGrammar") from None
                raise
            raise ValueError("invalid XGrammar payload")

    if not pool_available() or not xgrammar_available():
        raise RuntimeError("pool compiler requires msgspec and portable XGrammar")
    cfg = DeepSeekV41Config.from_model_dir(args.model)
    manager = CompilerLane.from_model_dir(args.model, cfg.vocab_size, vocab_type=Vocab)
    try:
        manager.warmup(warm_xgrammar=True)
        manager.finish_warmup()
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        limit = xgrammar_worker.address_limit(manager.cache_limit_bytes + (768 << 20))
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        serve(manager, CONSTRAINT_PLUGINS, sys.stdin.buffer, writer, ready=args.ready)
    finally:
        writer.close()
        manager.close()


if __name__ == "__main__":
    main()
