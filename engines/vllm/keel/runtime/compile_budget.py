# SPDX-License-Identifier: Apache-2.0
"""Request-local limits for constraint compilation and admission."""

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .env import env_int


@dataclass(slots=True)
class _Budget:
    deadline: float
    visits: int = 0
    stage: str = "schema"
    notify: Callable[[str], None] | None = None


_current: ContextVar[_Budget | None] = ContextVar("compile_budget", default=None)
manager_shutdown: ContextVar[threading.Event | None] = ContextVar(
    "grammar_manager_shutdown", default=None
)


@contextmanager
def manager_scope(shutdown: threading.Event):
    """Associate nested adapter calls with the manager that submitted the work."""
    token = manager_shutdown.set(shutdown)
    try:
        yield
    finally:
        manager_shutdown.reset(token)


class CompileLimit(ValueError):
    """Resource failures must never select a less restrictive fallback."""


def compile_timeout() -> float:
    # Stay inside the 30s synchronous Aux publication fence.
    return min(20000, max(1, env_int("KEEL_GRAMMAR_COMPILE_TIMEOUT_MS", 10000))) / 1000


def watch_compile(receipt, timeout_s, expire):
    """Retire only the inline receipt, leaving coalesced jobs to their workers."""
    if receipt.done():
        return
    timer = threading.Timer(timeout_s, expire)
    timer.daemon = True
    receipt.add_done_callback(lambda _: timer.cancel())
    try:
        timer.start()
    except RuntimeError:
        expire()


def check_budget(cost: int = 1) -> float:
    budget = _current.get()
    if budget is None:
        return float("inf")
    # Repeated local references can expand a small document into a large tree.
    budget.visits += cost
    if budget.visits > 65536:
        raise CompileLimit("grammar expansion exceeds budget")
    remaining = budget.deadline - time.monotonic()
    if remaining <= 0:
        raise CompileLimit("grammar compilation timed out")
    return remaining


def stage(name: str) -> None:
    budget = _current.get()
    if budget is not None:
        budget.stage = name
        check_budget()
        if budget.notify is not None:
            budget.notify(name)


@contextmanager
def compile_budget(deadline):
    outer = _current.get()
    if outer is not None:
        deadline = min(deadline, outer.deadline)
    budget = _Budget(deadline)
    token = _current.set(budget)
    try:
        check_budget()
        yield budget
        check_budget()
    finally:
        _current.reset(token)


def check_schema(value):
    """Bound the entire document, including unused definitions and tool lists."""
    pending = [(value, 1)]
    count = 0
    while pending:
        item, depth = pending.pop()
        count += 1
        if count > 16384 or depth > 64:
            raise CompileLimit("schema size or depth exceeds budget")
        if isinstance(item, (dict, list)):
            if len(item) > 1024:
                raise CompileLimit("schema container exceeds budget")
            children = item.values() if isinstance(item, dict) else item
            pending.extend((child, depth + 1) for child in children)
