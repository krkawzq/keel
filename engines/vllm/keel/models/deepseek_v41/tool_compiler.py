# SPDX-License-Identifier: Apache-2.0
"""Isolated CPU linker for DSML declarations. One private socket per vocabulary."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import pickle
import resource
import socket
import struct
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

if __name__ == "__main__":
    # Load only the NumPy compiler modules. The engine package initializers
    # import torch and register model implementations, even on CPU.
    from types import ModuleType

    root = Path(__file__).resolve().parents[4]
    for package in ("vllm", "vllm.keel", "vllm.keel.models"):
        module = ModuleType(package)
        module.__path__ = [str(root.joinpath(*package.split(".")))]
        sys.modules[package] = module

from vllm.keel.models.deepseek_v41.constraint_plan import Plan, Vocab, linker_library
from vllm.keel.models.deepseek_v41.schema_tools import _template, compile_graph
from vllm.keel.runtime.compile_budget import (
    CompileLimit,
    check_budget,
    check_schema,
    compile_budget,
    compile_timeout,
    manager_shutdown,
)

logger = logging.getLogger(__name__)
TOOL_TIMEOUT = 2.5
_MAX_FRAME = 80 << 20
_SIZE = struct.Struct("!I")


def _send(sock, value):
    # Only the two ends of the inherited socket exchange Python objects.
    data = pickle.dumps(value, protocol=5)
    if len(data) > _MAX_FRAME:
        raise CompileLimit("tool compiler frame exceeds budget")
    sock.sendall(_SIZE.pack(len(data)))
    sock.sendall(data)


def _receive(sock):
    def read(n):
        buf = bytearray(n)
        remaining = memoryview(buf)
        while remaining:
            timeout = check_budget(0)
            if timeout != float("inf"):
                sock.settimeout(timeout)
            count = sock.recv_into(remaining)
            if not count:
                raise EOFError
            remaining = remaining[count:]
        return buf

    (size,) = _SIZE.unpack(read(_SIZE.size))
    if size > _MAX_FRAME:
        raise CompileLimit("tool compiler frame exceeds budget")
    return pickle.loads(read(size))


def _serve(sock):
    pages = int(Path("/proc/self/statm").read_text().split()[0])
    limit = pages * os.sysconf("SC_PAGE_SIZE") + (768 << 20)
    soft, _ = resource.getrlimit(resource.RLIMIT_AS)
    if soft != resource.RLIM_INFINITY:
        limit = min(limit, soft)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    tokens, options, library = _receive(sock)
    vocab = Vocab(tokens, **options)
    if library:
        vocab._linker = ctypes.CDLL(library)
    while True:
        try:
            payload, plan_only, response, deadline = _receive(sock)
        except EOFError:
            return
        phase = "schema"

        def progress(name):
            nonlocal phase
            phase = name
            _send(sock, ("stage", name, None))

        try:
            with compile_budget(deadline) as budget:
                budget.notify = progress
                if payload is None:
                    from vllm.keel.models.deepseek_v41.schema_response import (
                        _lexical_rows,
                    )

                    _lexical_rows(vocab, False)
                    if linker_library(vocab):
                        _ = vocab.packed_trie, vocab.linker_pieces
                    for parallel in (True, False):
                        _template(vocab, parallel)
                    result = None
                else:
                    check_schema(payload)
                    if response:
                        from vllm.keel.models.deepseek_v41.schema_response import (
                            compile_response,
                        )
                        from vllm.keel.runtime.schema_plan import _WS

                        progress("fallback")
                        result = compile_response(
                            vocab,
                            payload,
                            host_factory=lambda _, rule: (
                                _WS,
                                ("value", rule, False),
                                _WS,
                            ),
                        )
                    else:
                        result = compile_graph(vocab, payload, plan_only=plan_only)
            _send(sock, ("ok", phase, result))
        except CompileLimit as exc:
            _send(sock, ("limit", phase, str(exc)))
        except (MemoryError, RecursionError, OverflowError):
            _send(sock, ("limit", phase, "tool compiler resource limit"))
        except ValueError:
            _send(sock, ("invalid", phase, None))
        except (KeyError, TypeError, AttributeError):
            _send(sock, ("limit", phase, "invalid tool structure"))


class _Compiler:
    def __init__(self, vocab):
        self.lock = threading.Lock()
        self.process = None
        self.sock = None
        self.plans = weakref.WeakValueDictionary()
        self.managers = weakref.WeakSet()
        self.retired = False
        self.finalizer = weakref.finalize(vocab, self.close)

    def _start(self, vocab):
        self.sock, child = socket.socketpair()
        with child:
            self.process = subprocess.Popen(
                [sys.executable, "-I", "-B", __file__, str(child.fileno())],
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="",
                    OMP_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                ),
            )
        options = dict(
            eos_id=vocab.eos_id,
            dsml_id=vocab.dsml_id,
            think_start_id=vocab.think_start_id,
            think_end_id=vocab.think_end_id,
            default_banned_ids=vocab.default_banned_ids,
        )
        self.sock.settimeout(check_budget())
        _send(
            self.sock,
            (
                vocab.decoded_tokens,
                options,
                getattr(linker_library(vocab), "_name", None),
            ),
        )

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None
        if self.process is not None:
            self.process.kill()
            self.process.wait()
            self.process = None

    def close_if_idle(self):
        if self.lock.acquire(blocking=False):
            try:
                self.close()
            finally:
                self.lock.release()

    def run(self, vocab, payload, plan_only, budget, *, response=False):
        budget.stage = "queue"
        if not self.lock.acquire(timeout=check_budget()):
            raise CompileLimit("tool compiler queue timed out")
        try:
            _active_manager()
            key = None
            if payload is not None and not response:
                tools = payload.get("tools")
                if isinstance(tools, list) and all(isinstance(t, dict) for t in tools):
                    key = json.dumps(
                        (
                            payload.get("parallel"),
                            payload.get("prefilled"),
                            sorted(json.dumps(t) for t in tools),
                        )
                    )
                    plan = self.plans.get(key)
                    if plan is not None:
                        return plan
            try:
                budget.stage = "startup"
                if self.process is not None and self.process.poll() is not None:
                    self.close()
                if self.process is None:
                    self._start(vocab)
                self.sock.settimeout(check_budget())
                _send(self.sock, (payload, plan_only, response, budget.deadline))
                budget.stage = "schema"
                while True:
                    status, budget.stage, result = _receive(self.sock)
                    if status != "stage":
                        break
                check_budget()
            except (OSError, EOFError, pickle.PickleError, MemoryError) as exc:
                self.close()
                raise CompileLimit("tool compiler timeout or worker failure") from exc
            except BaseException:
                # An interrupted exchange may leave a reply for the next request.
                self.close()
                raise
            if status == "limit":
                raise CompileLimit(result)
            if status != "ok":
                raise ValueError("invalid tool declaration")
            if key is not None and isinstance(result, Plan):
                self.plans[key] = result
            return result
        finally:
            self.lock.release()
            if self.retired:
                self.close_if_idle()


_lock = threading.Lock()
_compilers = weakref.WeakKeyDictionary()


def _active_manager():
    shutdown = manager_shutdown.get()
    if shutdown is not None and shutdown.is_set():
        raise RuntimeError("grammar manager closed")
    return shutdown


def _compiler(vocab):
    with _lock:
        # Serialize registration with retirement so a late compile cannot
        # create an orphan after its manager has finished closing.
        manager = _active_manager()
        compiler = _compilers.get(vocab)
        if compiler is None:
            compiler = _compilers[vocab] = _Compiler(vocab)
        if manager is not None:
            compiler.managers.add(manager)
        return compiler


def close_compiler(vocab):
    with _lock:
        manager = manager_shutdown.get()
        compiler = _compilers.get(vocab)
        if compiler is None or (
            manager is not None and manager not in compiler.managers
        ):
            return
        del _compilers[vocab]
    compiler.retired = True
    # The last exchange now owns cleanup even if other managers retain the vocab.
    compiler.finalizer.detach()
    compiler.close_if_idle()


def warm_compiler(vocab):
    deadline = time.monotonic() + 30
    with compile_budget(deadline) as budget:
        _compiler(vocab).run(vocab, None, True, budget)


def compile_declaration(vocab, payload, *, plan_only, response=False):
    start = time.monotonic()
    reason = "worker"
    budget = None
    try:
        deadline = start + min(TOOL_TIMEOUT, compile_timeout())
        with compile_budget(deadline) as budget:
            check_schema(payload)
            result = _compiler(vocab).run(
                vocab, payload, plan_only, budget, response=response
            )
            if isinstance(result, tuple):
                from .schema_plan import SchemaProgram

                budget.stage = "host"
                result = SchemaProgram(vocab, result, response=response)
            reason = "plan" if isinstance(result, Plan) else "host"
        return result
    except CompileLimit as exc:
        reason = str(exc)
        raise
    except ValueError:
        reason = "invalid"
        raise
    finally:
        elapsed = time.monotonic() - start
        if elapsed >= 0.1 or reason not in ("plan", "host"):
            tools = payload.get("tools")
            logger.warning(
                "Tool compilation backend=dsml-worker tools=%d plan_only=%s "
                "stage=%s elapsed_ms=%.1f result=%s",
                len(tools) if isinstance(tools, list) else 0,
                plan_only,
                budget.stage if budget is not None else "queue",
                elapsed * 1000,
                reason,
            )


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        _serve(channel)
