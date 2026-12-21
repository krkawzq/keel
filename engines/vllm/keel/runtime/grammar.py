# SPDX-License-Identifier: Apache-2.0
"""Constraint cursors, bounded plan cache and speculative previews."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import importlib.metadata
import json
import logging
import mmap
import os
import platform
import secrets
import stat
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from copy import copy
from dataclasses import dataclass, field
from functools import lru_cache
from operator import index
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch

from vllm.keel.ipc import schema_constants as sc

from . import portable
from .compile_budget import (
    CompileLimit,
    check_budget,
    check_schema,
    compile_budget,
    compile_timeout,
    manager_scope,
)
from .constraint_plan import Plan, Vocab
from .env import env_bool, env_int, env_str
from .json_plan import compile_json_object
from .schema_plan import compile_json_schema
from .slot_table import SlotTable

RING_SLOTS = 4
RING_MASK = RING_SLOTS - 1
TP_STALL_TIMEOUT_S = 120.0

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_CAPACITY = 128
_ADMISSION_LEASE_SECONDS = 120
_DEFAULT_MAX_ROLLBACK_TOKENS = 64


_GRAMMAR_SOURCE = Path(__file__).with_name("_grammar_native.cpp")


def _grammar_flags() -> tuple[str, ...]:
    return ("-march=native",) if env_bool("KEEL_GRAMMAR_MARCH_NATIVE") else ()


def _grammar_cache_paths(*, create: bool):
    import sysconfig

    if not _GRAMMAR_SOURCE.is_file():
        return
    flags = _grammar_flags()
    abi = (
        sysconfig.get_platform(), platform.libc_ver(), env_str("CXX", "c++"),
        flags, platform.node() if flags else None,
    )
    digest = hashlib.sha256(_GRAMMAR_SOURCE.read_bytes())
    digest.update(repr(abi).encode())
    roots = []
    if root := env_str("KEEL_CACHE_DIR"):
        roots.append(Path(root))
    if xdg := env_str("XDG_CACHE_HOME"):
        roots.append(Path(xdg) / "keel")
    elif home := env_str("HOME"):
        roots.append(Path(home) / ".cache" / "keel")
    # A predictable path in shared temporary storage must be private to this UID.
    with suppress(OSError):
        roots.append(Path(tempfile.gettempdir()) / f"keel-{os.getuid()}")
    for root in roots:
        try:
            if create:
                root.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = root.lstat()
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.getuid()
                or info.st_mode & 0o022
            ):
                continue
            yield root / f"_grammar_native-{digest.hexdigest()}.so"
        except OSError:
            continue


def build_grammar_native() -> Path:
    """Build before worker startup and atomically publish in a writable cache."""
    for target in _grammar_cache_paths(create=True):
        try:
            staging = tempfile.TemporaryDirectory(dir=target.parent)
        except OSError:
            continue
        with staging as directory:
            output = Path(directory) / target.name
            subprocess.run(
                [
                    env_str("CXX", "c++"),
                    "-O3",
                    *_grammar_flags(),
                    "-std=c++20",
                    "-shared",
                    "-fPIC",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(_GRAMMAR_SOURCE),
                    "-o",
                    str(output),
                ],
                check=True,
            )
            output.replace(target)
        return target
    raise OSError("No writable private grammar cache. Set KEEL_CACHE_DIR.")


def _native_library():
    path = next(
        (p for p in _grammar_cache_paths(create=False) if p.is_file()),
        _GRAMMAR_SOURCE.with_suffix(".so"),
    )
    if not path.is_file():
        return None
    lib = ctypes.CDLL(str(path))
    if not hasattr(lib, "keel_atomic_claim_u64"):
        logger.warning(
            "Rebuild the outdated grammar extension with build_grammar_native()"
        )
        return None
    ptr, size, u64 = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint64
    lib.keel_mask_classify_extract_batch.argtypes = (
        ptr,
        size,
        size,
        ptr,
        size,
        size,
        ptr,
        ptr,
        ptr,
        ptr,
        ctypes.c_int,
        ptr,
        ptr,
        ptr,
        ptr,
    )
    lib.keel_mask_classify_extract_batch.restype = ctypes.c_int
    if hasattr(lib, "keel_plan_preview_tail"):
        num = ctypes.c_int32
        lib.keel_plan_preview_tail.argtypes = (
            ptr, num, ptr, ptr, num, ptr, ptr, ptr, size, size, size
        )
        lib.keel_scatter_tp_shards.argtypes = (
            ptr, ptr, ptr, ptr, size, size, size, size, size
        )
        lib.keel_self_loop_prefix_len.argtypes = (
            ctypes.c_char_p, num, num, ptr, num
        )
    lib.keel_atomic_claim_u64.argtypes = (ptr, u64)
    lib.keel_atomic_claim_u64.restype = ctypes.c_bool
    lib.keel_atomic_wait_u64.argtypes = (ptr, u64, ptr, u64)
    lib.keel_atomic_wait_u64.restype = ctypes.c_int
    lib.keel_atomic_store_release_u64.argtypes = (ptr, u64)
    lib.keel_atomic_store_release_u64.restype = None
    lib.keel_atomic_load_acquire_u64.argtypes = (ptr,)
    lib.keel_atomic_load_acquire_u64.restype = u64
    if hasattr(lib, "keel_schema_vocab_create_v2"):
        i32, i64 = ctypes.c_int32, ctypes.c_int64
        if hasattr(lib, "keel_schema_admission_budget"):
            lib.keel_schema_admission_budget.argtypes = (u64,)
            lib.keel_schema_admission_budget.restype = None
        lib.keel_schema_vocab_create_v2.argtypes = (ptr, size)
        lib.keel_schema_vocab_create_v2.restype = ptr
        lib.keel_schema_vocab_destroy.argtypes = (ptr,)
        lib.keel_schema_vocab_destroy.restype = None
        lib.keel_schema_program_create.argtypes = (ptr, ptr, size)
        lib.keel_schema_program_create.restype = ptr
        lib.keel_schema_program_destroy.argtypes = (ptr,)
        lib.keel_schema_program_destroy.restype = None
        lib.keel_schema_initial_state.argtypes = (ptr,)
        lib.keel_schema_initial_state.restype = u64
        lib.keel_schema_accept_token.argtypes = (ptr, u64, i32)
        lib.keel_schema_accept_token.restype = i64
        lib.keel_schema_fill_mask.argtypes = (ptr, u64, ptr, ptr, ptr)
        lib.keel_schema_fill_mask.restype = ctypes.c_int
        lib.keel_schema_self_loop_kind.argtypes = (ptr, u64)
        lib.keel_schema_self_loop_kind.restype = ctypes.c_int
        lib.keel_schema_preview_tail.argtypes = (
            ptr,
            u64,
            ptr,
            i32,
            size,
            size,
            ptr,
            ptr,
            ptr,
        )
        lib.keel_schema_preview_tail.restype = ctypes.c_int
        if hasattr(lib, "keel_schema_program_memory_bytes"):
            lib.keel_schema_program_memory_bytes.argtypes = (ptr,)
            lib.keel_schema_program_memory_bytes.restype = size
        if hasattr(lib, "keel_schema_state_retain"):
            lib.keel_schema_state_retain.argtypes = (ptr, u64)
            lib.keel_schema_state_retain.restype = None
            lib.keel_schema_state_release.argtypes = (ptr, u64)
            lib.keel_schema_state_release.restype = None
    return lib


_native = _native_library()
_native_tp = getattr(_native, "keel_scatter_tp_shards", None)
_native_preview = getattr(_native, "keel_plan_preview_tail", None)
_native_prefix = getattr(_native, "keel_self_loop_prefix_len", None)
_wait_backend_reported = False
if _native is None:
    _atomic = ctypes.CDLL("libatomic.so.1")
    _atomic.__atomic_load_8.argtypes = (ctypes.c_void_p, ctypes.c_int)
    _atomic.__atomic_load_8.restype = ctypes.c_uint64
    _atomic.__atomic_store_8.argtypes = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int)
    _atomic.__atomic_store_8.restype = None
    _atomic.__atomic_compare_exchange_8.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_bool,
        ctypes.c_int,
        ctypes.c_int,
    )
    _atomic.__atomic_compare_exchange_8.restype = ctypes.c_bool


def _aligned(address):
    if not address or address % 8:
        raise ValueError("expected an aligned grammar sequence word")


def _claim(address, value):
    _aligned(address)
    if _native is not None:
        return _native.keel_atomic_claim_u64(address, value)
    empty = ctypes.c_uint64()
    return _atomic.__atomic_compare_exchange_8(
        address, ctypes.byref(empty), value, False, 4, 2
    )


def _load(address, order=2):
    _aligned(address)
    if _native is not None:
        return _native.keel_atomic_load_acquire_u64(address)
    return _atomic.__atomic_load_8(address, order)


def _store(address, value, order=3):
    _aligned(address)
    if _native is not None:
        _native.keel_atomic_store_release_u64(address, value)
    else:
        _atomic.__atomic_store_8(address, value, order)


def _wait(address, seq, cancel, timeout):
    global _wait_backend_reported
    _aligned(address)
    _aligned(cancel)
    if _native is not None:
        result = _native.keel_atomic_wait_u64(
            address, seq, cancel, min(2**63 - 1, int(max(0, timeout) * 1e9))
        )
    else:
        start = time.monotonic()
        deadline = start + timeout
        while True:
            if _load(cancel):
                return False
            value = _load(address)
            if value >= seq:
                result = 0 if value == seq else 3
                break
            now = time.monotonic()
            if now >= deadline:
                result = 2
                break
            if now - start >= 0.00002:
                time.sleep(min(0.00005, deadline - now))
    if not _wait_backend_reported:
        _wait_backend_reported = True
        if _native is not None:
            logger.info("grammar atomic wait backend=keel_atomic_wait_u64")
        else:
            logger.warning("grammar atomic wait backend=libatomic Python polling")
    if result == 1 or _load(cancel):
        return False
    if result == 2:
        raise TimeoutError(f"grammar publication timed out for sequence {seq}")
    if result == 3:
        raise RuntimeError(f"stale grammar sequence {seq}")
    return result == 0


class _Cancellation(threading.Event):
    def __init__(self):
        super().__init__()
        self.word = ctypes.c_uint64()

    def set(self):
        _store(ctypes.addressof(self.word), 1)
        super().set()


@dataclass(slots=True)
class GrammarBatch:
    """CPU output indexed by destination row. Sparse IDs are global and padded
    with -1. A row with count above the cap has no sparse representation.
    """

    masks: torch.Tensor
    active: torch.Tensor
    popcount: torch.Tensor
    forced: torch.Tensor
    sparse_ids: torch.Tensor | None = None


def _check_tensor(tensor, dtype, shape):
    if (
        tensor.device.type != "cpu"
        or tensor.dtype != dtype
        or tensor.shape != shape
        or not tensor.is_contiguous()
        or tensor.data_ptr() % tensor.element_size()
    ):
        raise ValueError(f"expected contiguous aligned CPU {dtype} tensor {shape}")


def _output(n, width, masks, active, forced, popcount, sparse_cap):
    def get(tensor, dtype, shape):
        if tensor is None:
            return torch.empty(shape, dtype=dtype, device="cpu")
        _check_tensor(tensor, dtype, shape)
        return tensor

    if not 0 <= n < 2**31 or not 0 < width < 2**31 or not 0 <= sparse_cap < 2**31:
        raise ValueError("invalid grammar width or sparse capacity")
    spans = sorted(
        (t.data_ptr(), t.data_ptr() + t.nbytes)
        for t in (masks, active, forced, popcount)
        if t is not None and t.numel()
    )
    if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
        raise ValueError("grammar output tensors overlap")
    return GrammarBatch(
        get(masks, torch.int32, (n, (width + 31) // 32)),
        get(active, torch.uint8, (n,)),
        get(popcount, torch.int32, (n,)),
        get(forced, torch.int32, (n,)),
        get(None, torch.int32, (n, sparse_cap)) if sparse_cap else None,
    )


def _extract(full, vocab, out, begin, width, rows=None, cached=None, leaders=None):
    """Scatter a compact validated CPU batch, keeping padded bits out of counts."""
    cap = 0 if out.sparse_ids is None else out.sparse_ids.size(1)
    if _native is not None:
        status = _native.keel_mask_classify_extract_batch(
            full.data_ptr(),
            full.size(0),
            vocab,
            None if rows is None else rows.ctypes.data,
            begin,
            width,
            out.masks.data_ptr(),
            out.active.data_ptr(),
            out.popcount.data_ptr(),
            out.forced.data_ptr(),
            cap,
            out.sparse_ids.data_ptr() if cap else None,
            None if cached is None else cached[0].ctypes.data,
            None if cached is None else cached[1].ctypes.data,
            None if leaders is None else leaders.ctypes.data,
        )
        if status:
            raise ValueError("invalid grammar batch or leader mapping")
        return
    bits = np.unpackbits(full.numpy().view(np.uint8), axis=1, bitorder="little")[
        :, :vocab
    ]
    if leaders is not None:
        bits = bits[leaders]
    index = slice(0, len(bits)) if rows is None else rows
    counts = bits.sum(axis=1, dtype=np.int32)
    out.popcount.numpy()[index] = counts
    out.active.numpy()[index] = counts > 0
    out.forced.numpy()[index] = np.where(counts == 1, bits.argmax(axis=1), -1)
    local = np.zeros((len(bits), out.masks.size(1) * 32), dtype=np.uint8)
    valid = min(width, max(0, vocab - begin))
    local[:, :valid] = bits[:, begin : begin + valid]
    out.masks.numpy()[index] = np.packbits(local, axis=1, bitorder="little").view(
        np.int32
    )
    if cap:
        ids = out.sparse_ids.numpy()
        ids[index] = -1
        for i in np.flatnonzero((counts > 0) & (counts <= cap)):
            ids[i if rows is None else rows[i], : counts[i]] = np.flatnonzero(bits[i])


def classify_masks(
    full: torch.Tensor,
    vocab_size: int,
    *,
    vocab_begin: int = 0,
    local_w: int | None = None,
    sparse_cap: int = 0,
) -> GrammarBatch:
    """Classify full CPU masks and copy the requested shard in one pass."""
    if not 0 < vocab_size < 2**31 or not 0 <= vocab_begin < 2**31:
        raise ValueError("invalid vocabulary")
    _check_tensor(full, torch.int32, (len(full), (vocab_size + 31) // 32))
    width = vocab_size - vocab_begin if local_w is None else local_w
    out = _output(len(full), width, None, None, None, None, sparse_cap)
    _extract(full, vocab_size, out, vocab_begin, width)
    return out


def _row_stats(mask, vocab):
    if _native is None:
        bits = np.unpackbits(mask.numpy().view(np.uint8), bitorder="little")[:vocab]
        count = int(bits.sum())
        return count, int(bits.argmax()) if count == 1 else -1
    result = (ctypes.c_int32 * 3)()
    ptr = ctypes.addressof(result)
    status = _native.keel_mask_classify_extract_batch(
        mask.data_ptr(),
        1,
        vocab,
        None,
        0,
        0,
        None,
        ptr,
        ptr + 4,
        ptr + 8,
        0,
        None,
        None,
        None,
        None,
    )
    if status:
        raise ValueError("invalid grammar mask")
    return result[1], result[2]


class _XCursor:
    def __init__(self, matcher, size):
        self.matcher = matcher
        self.size = size

    def fork(self):
        return _XCursor(self.matcher.fork(), self.size)

    def accept_token(self, token):
        return self.matcher.accept_token(token)

    def is_terminated(self):
        return self.matcher.is_terminated()

    def mask(self):
        mask = torch.full((1, (self.size + 31) // 32), -1, dtype=torch.int32,
                          device="cpu")
        self.matcher.fill_next_token_bitmask(mask)
        if self.size % 32:
            mask[0, -1] &= (1 << (self.size % 32)) - 1
        return mask[0].numpy()


@lru_cache(maxsize=2)
def _xgrammar_info(tokens, eos_id):
    # Share only immutable tokenizer metadata. Every restored session
    # constructs its own mutable matcher.
    import xgrammar as xgr

    return xgr.TokenizerInfo(list(tokens), stop_token_ids=[eos_id])


class _XCompiled:
    def __init__(self, vocab, kind, payload):
        self.size = vocab.vocab_size
        info = _xgrammar_info(vocab.decoded_tokens, vocab.eos_id)
        # A native compiler can hold the GIL or crash. Use exec with no inherited
        # CUDA context and reap the worker even if it never returns.
        data = json.dumps((kind, payload, info.serialize_json())).encode()
        try:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("xgrammar_worker.py"))],
                input=data,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"),
                timeout=min(check_budget(), compile_timeout()),
            )
        except subprocess.TimeoutExpired as exc:
            raise CompileLimit("XGrammar compilation timed out") from exc
        if result.returncode == 2 and result.stdout == b"invalid":
            raise ValueError("invalid XGrammar payload")
        if result.returncode:
            raise CompileLimit(f"XGrammar worker exited with {result.returncode}")
        try:
            self._load_serialized(info, result.stdout)
        except ValueError as exc:
            raise CompileLimit("invalid XGrammar worker response") from exc

    @classmethod
    def from_serialized(cls, vocab, raw: bytes):
        """Create a local matcher factory without invoking a compiler."""
        program = cls.__new__(cls)
        program.size = vocab.vocab_size
        info = _xgrammar_info(vocab.decoded_tokens, vocab.eos_id)
        program._load_serialized(info, raw)
        return program

    def _load_serialized(self, info, raw):
        import xgrammar as xgr

        if type(raw) is not bytes or not 0 < len(raw) <= 64 << 20:
            raise ValueError("invalid XGrammar program extent")
        grammar = xgr.CompiledGrammar.deserialize_json(raw.decode(), info)
        if not 0 <= grammar.memory_size_bytes <= 64 << 20:
            raise ValueError("oversized XGrammar program")
        self.grammar = grammar
        self.memory_size_bytes = grammar.memory_size_bytes

    def session(self):
        import xgrammar as xgr

        return _XCursor(xgr.GrammarMatcher(self.grammar), self.size)


def _spec(constraint):
    data = dict(constraint)
    if isinstance(data.get("digest"), (bytes, memoryview, bytearray)):
        data["digest"] = bytes(data["digest"]).hex()
    return json.loads(portable.encode(data, 4 << 20))


def _compiler_digest(compiled):
    return _compiler_type_digest(type(compiled))


@lru_cache(maxsize=32)
def _compiler_type_digest(compiled_type):
    # Bind the implementation as well as the language. Native state handles
    # themselves are local to the process that allocated the matcher.
    import sys

    h = hashlib.sha256()
    module = sys.modules[compiled_type.__module__]
    for path in (Path(__file__), Path(module.__file__)):
        h.update(path.read_bytes())
    if _native is not None:
        h.update(Path(_native._name).read_bytes())
    return h.hexdigest()


class ConstraintCompiler(Protocol):
    def __call__(
        self, vocab: Vocab, kind: str, payload: str, *, plan_only: bool
    ) -> Any | None: ...


@dataclass(frozen=True)
class GrammarBackend:
    """Adapter hooks bound to a vocabulary type before creating managers.

    A custom compiler returns None for unknown languages and for host-only
    programs when plan_only is set. Only the owner constructs host cursors.
    """

    compile_payload: ConstraintCompiler | None = None
    schema_host: Callable[[Vocab, Any], Any] | None = None
    warmup: Callable[[Vocab, bool], None] | None = None
    plan_identity: str | None = None
    compile_limits: dict[str, float] = field(default_factory=dict)
    close: Callable[[Vocab], None] | None = None
    compile_fallback: Callable[[Vocab, str, str, str], Any | None] | None = None

    def register(self, vocab_type: type[Vocab]) -> None:
        """Scope custom languages to the adapter's vocabulary subclass."""
        if vocab_type is Vocab or "grammar_backend" in vars(vocab_type):
            raise ValueError("expected an unregistered adapter vocabulary")
        vocab_type.grammar_backend = self


def _fingerprint(vocab):
    return _vocab_digest(
        vocab.decoded_tokens, vocab.vocab_size, vocab.eos_id,
        vocab.fingerprint_ids, vocab.default_banned_ids,
    )


@lru_cache(maxsize=4)
def _vocab_digest(tokens, size, eos, special_ids, banned):
    h = hashlib.sha256()
    for token in tokens:
        h.update(len(token).to_bytes(4, "little"))
        h.update(token)
    h.update(portable.encode([size, eos, *special_ids, sorted(banned)]))
    return h.hexdigest()


class GrammarSession:
    """Compiled control state with a bounded rollback window and isolated previews."""

    def __init__(
        self,
        compiled_grammar,
        vocab,
        *,
        max_rollback_tokens: int = _DEFAULT_MAX_ROLLBACK_TOKENS,
        activation: int = sc.CONSTRAINT_ACTIVATION_IMMEDIATE,
        trigger_token_ids: Sequence[int] = (),
        bound_token_id: int | None = None,
        in_thinking: bool = False,
        thinking_end_token_id: int | None = None,
    ) -> None:
        self._vocab_size = vocab.vocab_size
        self._eos = vocab.eos_id
        self._compiled = compiled_grammar
        self._constraint = None
        self._used_fallback = False
        self._replica = False
        self._shared_only = False
        self._deferred_token = None
        self._mask_generation = 0
        self._masks_paused = False
        self._vocab = vocab
        self._plan = compiled_grammar if isinstance(compiled_grammar, Plan) else None
        self.activation = activation
        self._initial_thinking = in_thinking
        self.thinking_end_token_id = thinking_end_token_id
        self.trigger_token_ids = tuple(trigger_token_ids)
        if (activation == sc.CONSTRAINT_ACTIVATION_TRIGGERED) != bool(
            self.trigger_token_ids
        ):
            raise ValueError("inconsistent trigger activation")
        if any(not 0 <= t < self._vocab_size for t in self.trigger_token_ids):
            raise ValueError("invalid trigger token")
        self.bound_token_id = bound_token_id
        self._failure = [0] * len(self.trigger_token_ids)
        for i in range(1, len(self.trigger_token_ids)):
            self._failure[i] = self._advance(
                self._failure[i - 1], self.trigger_token_ids[i]
            )
        self._lock = threading.Lock()
        self.state_epoch = 0
        self._progress_history = deque(maxlen=max_rollback_tokens)
        self._bitmask_dev = None
        self.reset()

    def _advance(self, progress: int, token: int) -> int:
        while progress and token != self.trigger_token_ids[progress]:
            progress = self._failure[progress - 1]
        return progress + int(token == self.trigger_token_ids[progress])

    def _portable_cursor(self):
        with self._lock:
            self._materialize_locked()
            active = self.is_constrained()
            work = self._snapshot_mask_work_locked() if active else None
            cursor = dict(
                trigger_progress=self.trigger_progress, bound_fired=self.bound_fired,
                in_thinking=self.in_thinking, after_eos=self.tokens_after_eos,
                state=int(self._state), stack=int(self._stack),
                terminated=self.is_terminated(), rollback=len(self._progress_history),
            )
        mask = torch.full(
            (1, (self._vocab_size + 31) // 32), -1, dtype=torch.int32, device="cpu"
        )
        forced = -1
        if cursor["terminated"]:
            mask.zero_()
        elif work is not None:
            _, forced = self._compute_mask_from_snapshot(work, mask, 0)
        raw = mask.numpy().view(np.uint32)[0]
        if self._vocab_size % 32:
            raw[-1] &= (1 << (self._vocab_size % 32)) - 1
        return dict(
            cursor, active=active, forced=int(forced),
            can_finish=bool(int(raw[self._eos >> 5]) & (1 << (self._eos & 31))),
            mask_digest=hashlib.sha256(raw.astype("<u4", copy=False)).hexdigest(),
        )

    def _replay_portable(self, tokens):
        start = 0 if self.is_constrained() else None
        accepted = 0
        i = 0
        packed = None
        # Only the private replay cursor is mutated here. Preserve every
        # checkpoint still reachable by rollback, even for long inert runs.
        window = self._progress_history.maxlen
        while i < len(tokens):
            if len(tokens) - i >= 32:
                if start is None and not self.trigger_progress:
                    guards = (
                        (self.thinking_end_token_id,) if self.in_thinking
                        and self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING
                        else (self.trigger_token_ids[0], self.bound_token_id)
                    )
                    stop = len(tokens)
                    for guard in guards:
                        if guard is not None:
                            try:
                                stop = tokens.index(guard, i, stop)
                            except ValueError:
                                pass
                    if stop > i:
                        checkpoint = (
                            0, False, self.in_thinking, -1, self._state,
                            self._stack, self._matcher,
                        )
                        self._progress_history.extend([checkpoint] * min(stop - i, window))
                        self.state_epoch += stop - i
                        i = stop
                        if i == len(tokens):
                            break
                elif self._loop is not None:
                    if packed is None:
                        packed = np.asarray(tokens, dtype=np.int32)
                    n = self.self_loop_prefix_len(packed[i:])
                    if n:
                        self._progress_history.extend([self._loop_cursor] * min(n, window))
                        self.state_epoch += n
                        accepted += n
                        i += n
                        if i == len(tokens):
                            break
            token = tokens[i]
            accepted += int(self.is_constrained())
            if not self.accept_token(token):
                raise ValueError("portable grammar rejected committed history")
            if start is None and self.is_constrained():
                start = i + 1
            i += 1
        return dict(activated=start is not None, activation_gen_idx=start,
                    accepted=accepted)

    def _checkpoint(self, tokens, boundary):
        compiled = type(self._compiled)
        compiler = compiled.__module__ + "." + compiled.__qualname__
        if compiled is Plan and self._vocab.grammar_backend is not None:
            compiler = self._vocab.grammar_backend.plan_identity or compiler
        if compiled is _XCompiled:
            compiler += ":" + importlib.metadata.version("xgrammar")
        spec = _spec(self._constraint)
        matcher = type(self._matcher)
        identity = dict(
            compiler=compiler, compiler_abi=1, build=_compiler_digest(self._compiled),
            fallback=self._used_fallback,
            vocab=_fingerprint(self._vocab),
            matcher=matcher.__module__ + "." + matcher.__qualname__,
            key=json.loads(portable.encode(GrammarManager._compile_key(spec))),
        )
        cursor = self._portable_cursor()
        return portable.seal(dict(
            spec=spec, identity=identity, cache_digest=portable.digest(identity),
            compile_status="ready", history=list(tokens), **boundary,
            initial_thinking=self._initial_thinking, end_id=self.thinking_end_token_id,
            state_epoch=self.state_epoch, rollback_limit=self._progress_history.maxlen,
            cursor=cursor, cursor_digest=portable.digest(cursor),
        ), portable.MAX_GRAMMAR)

    def _restore_rollback_depth(self, depth):
        # A rejected suffix can evict older checkpoints from a full deque.
        # Replay must never grant more rollback than the source retained.
        if portable.uint(depth, 16) > len(self._progress_history):
            raise ValueError("invalid grammar rollback depth")
        while len(self._progress_history) > depth:
            self._progress_history.popleft()

    def export_portable(self, history_tokens=(), *, replicated_plan=False):
        """Use the owner's retained output journal, including pre-trigger tokens."""
        if self._replica and not replicated_plan:
            return None
        if self._constraint is None:
            raise ValueError("missing canonical constraint")
        portable.validate_history(history_tokens, self._vocab_size)
        replay = self.fork()
        replay.reset()
        boundary = replay._replay_portable(history_tokens)
        result = self._checkpoint(history_tokens, boundary)
        replay._restore_rollback_depth(result["cursor"]["rollback"])
        if result["cursor"] != replay._portable_cursor():
            raise ValueError("history disagrees with live grammar cursor")
        return result

    @classmethod
    def import_portable(cls, manager, checkpoint, *, program=None):
        portable.verify(checkpoint, portable.MAX_GRAMMAR)
        if checkpoint["compile_status"] != "ready":
            if checkpoint["compile_status"] == "error":
                manager.import_compile(checkpoint)
            raise ValueError("compile receipt is not a grammar cursor")
        tokens = checkpoint["history"]
        portable.validate_history(tokens, manager.vocab_size)
        limit = portable.uint(checkpoint["rollback_limit"], 16)
        if limit > manager._max_rollback_tokens:
            raise ValueError("unsupported rollback window")
        spec = checkpoint["spec"]
        options = dict(
            in_thinking=checkpoint["initial_thinking"],
            thinking_end_token_id=checkpoint["end_id"],
            max_rollback_tokens=limit,
        )
        if program is None:
            result = manager.create_session(spec, **options)
        else:
            from .grammar_codec import import_program

            if manager._shutdown.is_set():
                raise RuntimeError("grammar manager closed")
            compiled, fallback = import_program(manager, program, spec)
            if fallback is not checkpoint["identity"]["fallback"]:
                raise ValueError("imported grammar fallback mismatch")
            result = manager._bind_session(
                spec, compiled, used_fallback=fallback, **options
            )
        if result is None:
            raise ValueError("missing portable constraint")
        boundary = result._replay_portable(tokens)
        result._restore_rollback_depth(checkpoint["cursor"]["rollback"])
        epoch = portable.uint(checkpoint["state_epoch"])
        if epoch < result.state_epoch:
            raise ValueError("invalid grammar epoch")
        result.state_epoch = epoch
        if result._checkpoint(tokens, boundary)["digest"] != checkpoint["digest"]:
            raise ValueError("incompatible grammar or cursor digest")
        if program is not None and manager._shutdown.is_set():
            raise RuntimeError("grammar manager closed")
        return result

    def device_plan(self, steps: int = 5):
        if (
            self._plan is None
            or self._shared_only
            or self._plan.max_pop * steps + 4 > 32
            or self._near_limit(steps)
            or not self.is_constrained()
            or self.trigger_progress < len(self.trigger_token_ids)
        ):
            return None
        if (
            self._plan.bitmap is not None
            and self._plan.uses_depth_stack
            and self._stack.bit_length() + 2 * self._plan.max_push * steps > 64
        ):
            return None
        return self._plan, self._state, self._stack

    def fresh(self):
        """Replay a restore from the immutable program owned by this slot."""
        session = GrammarSession(
            self._compiled, self._vocab,
            max_rollback_tokens=self._progress_history.maxlen,
            activation=self.activation, trigger_token_ids=self.trigger_token_ids,
            bound_token_id=self.bound_token_id, in_thinking=self._initial_thinking,
            thinking_end_token_id=self.thinking_end_token_id,
        )
        session._constraint = self._constraint
        session._used_fallback = self._used_fallback
        session._replica = self._replica
        session._shared_only = self._shared_only
        return session

    def overlap_plan(self, verify_steps: int, draft_steps: int):
        """Require an exact stack transfer between two bounded GPU previews."""
        info = self.device_plan(max(verify_steps, draft_steps + 1))
        if info is None:
            return None
        plan, _, stack = info
        if plan.uses_depth_stack:
            # Each kernel reads its own suffix. Across the boundary every bit
            # must survive even if Verify only pushes and Draft only pops.
            steps = verify_steps + draft_steps
            bits = max(stack.bit_length(), plan.bitmap_bits)
            if bits + 2 * plan.max_push * steps > 64 or self._near_limit(steps):
                return None
        return info

    @property
    def is_host_cursor(self) -> bool:
        """True when this session relies on a host cursor rather than a device Plan."""
        return self._plan is None

    def is_in_self_loop(self, expected_epoch: int | None = None) -> bool:
        """True when a host-cursor session is inside an O(1) self-loop (OP_STRING / OP_RAW)."""
        with self._lock:
            self._materialize_locked()
            if (
                self._plan is not None
                or self.is_terminated()
                or not self.is_constrained()
                or self.trigger_progress < len(self.trigger_token_ids)
            ):
                return False
            if expected_epoch is not None and self.state_epoch != expected_epoch:
                return False
            if self._loop is not None:
                return True
            matcher = self._matcher
            if matcher is None:
                return False
            resolve = getattr(matcher, "self_loop", None)
            if resolve is None:
                return False
            loop = resolve()
            if loop is not None:
                self._loop = loop
                self._loop_cursor = (
                    self.trigger_progress,
                    self.bound_fired,
                    self.in_thinking,
                    self.tokens_after_eos,
                    self._state,
                    self._stack,
                    self._matcher,
                )
                return True
            return False

    def _snapshot_mask_work_locked(self):
        """Capture an immutable/detached snapshot for off-lock mask computation."""
        if self.trigger_progress < len(self.trigger_token_ids):
            return ("trigger", self.trigger_token_ids[self.trigger_progress])
        if self._plan is not None:
            return ("plan", self._plan, self._state, self._stack, self._near_limit())
        return ("matcher", self._matcher.fork())

    def _compute_mask_from_snapshot(self, work, full: torch.Tensor, row: int) -> tuple[int, int]:
        kind = work[0]
        if kind == "trigger":
            token = work[1]
            full[row].zero_()
            full[row, token >> 5] = ctypes.c_int32(1 << (token & 31)).value
            return 1, token
        if kind == "plan":
            _, plan, state, stack, near_limit = work
            src = plan.mask(state, stack)
            if near_limit:
                remaining = 255 - (stack.bit_length() + 1) // 2
                allowed = np.zeros(src.size * 32, dtype=np.bool_)
                allowed[: self._vocab_size] = self._vocab.open_counts <= remaining
                src = src & np.packbits(allowed, bitorder="little").view(np.int32)
            np.copyto(full.numpy()[row], src, casting="no")
            return _row_stats(full[row], self._vocab_size)
        matcher = work[1]
        fill_into = getattr(matcher, "fill_mask_into", None)
        if fill_into is not None:
            return fill_into(full.numpy()[row])
        src = matcher.mask()
        np.copyto(full.numpy()[row], src, casting="no")
        return _row_stats(full[row], self._vocab_size)

    def pause_masks(self, paused: bool) -> None:
        with self._lock:
            self._mask_generation += 1
            self._masks_paused = paused
            self._anchor = None
            self._suffix = ()
            self._suffix_complete = False

    def prepare_next_mask(
        self, expected_epoch: int | None = None, generation: int | None = None
    ) -> bool:
        """Pre-compute and cache the current anchor mask off the hot path.

        Computes into a local temporary buffer without holding ``self._lock``,
        then re-verifies ``state_epoch`` under the lock before publishing
        ``self._anchor`` so concurrent token acceptance or rollback can never
        be polluted by a stale mask.
        """
        with self._lock:
            if self.is_terminated() or self._masks_paused:
                return False
            if generation is None:
                generation = self._mask_generation
            elif generation != self._mask_generation:
                return False
            epoch = self.state_epoch
            if expected_epoch is not None and epoch != expected_epoch:
                return False
            self._materialize_locked()
            if not self.is_constrained():
                return True
            if self._anchor is not None:
                return True
            work = self._snapshot_mask_work_locked()
        with torch.inference_mode(False):
            full = torch.empty(
                (1, (self._vocab_size + 31) // 32), dtype=torch.int32, device="cpu"
            )
        count, token = self._compute_mask_from_snapshot(work, full, 0)
        with self._lock:
            if (self.is_terminated() or self.state_epoch != epoch
                    or generation != self._mask_generation):
                return False
            if expected_epoch is not None and self.state_epoch != expected_epoch:
                return False
            if self._anchor is None:
                self._anchor = (full, 0, count, token)
            return True

    def is_terminated(self) -> bool:
        return self.tokens_after_eos >= 0

    def is_constrained(self, extra_generated: Iterable[int] = ()) -> bool:
        if self.is_terminated():
            return False
        if self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING:
            return not self.in_thinking or self.thinking_end_token_id in extra_generated
        if self.activation == sc.CONSTRAINT_ACTIVATION_IMMEDIATE or self.bound_fired:
            return True
        progress = self.trigger_progress
        if progress == len(self.trigger_token_ids):
            return True
        if not progress and type(extra_generated) in (list, tuple):
            if not extra_generated:
                return False
            if self.trigger_token_ids[0] not in extra_generated:
                return self.bound_token_id in extra_generated
        for token in extra_generated:
            progress = self._advance(progress, token)
            if token == self.bound_token_id or progress == len(self.trigger_token_ids):
                return True
        return False

    def trigger_guard_token(self) -> int:
        if self.is_terminated() or self.is_constrained():
            return -1
        if self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING:
            return (
                self.thinking_end_token_id
                if self.thinking_end_token_id is not None
                else -1
            )
        if self.bound_token_id is not None:
            return self.bound_token_id
        return self.trigger_token_ids[0] if len(self.trigger_token_ids) == 1 else -1

    def commit_masked_token(self, token: int) -> bool:
        """Journal one nonterminal transition certified by the current full mask."""
        with self._lock:
            if (
                self._anchor is not None and self._plan is None
                and self.is_constrained() and token != self._eos
                and self.trigger_progress == len(self.trigger_token_ids)
            ):
                if not 0 <= token < self._vocab_size:
                    return False
                if self._loop is not None and (
                    self._loop[token >> 3] & (1 << (token & 7))
                ):
                    self._progress_history.append(self._loop_cursor)
                    self.state_epoch += 1
                    return True
                mask, row, _, _ = self._anchor
                if not (int(mask.numpy()[row, token >> 5]) & (1 << (token & 31))):
                    return False
                self._progress_history.append((
                    self.trigger_progress, self.bound_fired, self.in_thinking,
                    self.tokens_after_eos, self._state, self._stack, self._matcher,
                ))
                self._deferred_token = token
                self._invalidate_locked()
                return True
        return self.accept_token(token)

    def _materialize_locked(self):
        """Advance a private copy. Failure leaves the old checkpoint reversible."""
        if self._deferred_token is None:
            return
        matcher = self._matcher.fork()
        if not matcher.accept_token(self._deferred_token):
            raise ValueError("host matcher rejected a mask-certified token")
        if matcher.is_terminated():
            self.tokens_after_eos = 0
        self._matcher = matcher
        self._cursor_shared = False
        self._deferred_token = None

    def accept_token(self, token_id: int) -> bool:
        token = int(token_id)
        if not 0 <= token < self._vocab_size:
            return False
        with self._lock:
            self._materialize_locked()
            if (
                self._loop is not None
                and token != self._eos
                and self._loop[token >> 3] & (1 << (token & 7))
            ):
                self._progress_history.append(self._loop_cursor)
                self.state_epoch += 1
                return True
            progress = self.trigger_progress
            checkpoint = (
                progress,
                self.bound_fired,
                self.in_thinking,
                self.tokens_after_eos,
                self._state,
                self._stack,
                self._matcher,
            )
            if self.tokens_after_eos >= 0:
                self.tokens_after_eos += 1
            elif (
                self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING
                and self.in_thinking
            ):
                self.in_thinking = token != self.thinking_end_token_id
            elif progress < len(self.trigger_token_ids):
                if self.bound_fired and token != self.trigger_token_ids[progress]:
                    return False
                self.trigger_progress = self._advance(progress, token)
                self.bound_fired |= token == self.bound_token_id
            elif self._plan is not None:
                words = self._plan_mask()
                if not (int(words[token >> 5]) & (1 << (token & 31))):
                    return False
                if token == self._eos:
                    self.tokens_after_eos = 0
                else:
                    target, stack = self._plan.step(self._state, self._stack, token)
                    if target < 0:
                        return False
                    self._state, self._stack = target, stack
            else:
                # Store persistent checkpoints only for committed tokens. A detached
                # preview has a zero-length history and can mutate its own cursor.
                matcher = (
                    self._matcher.fork()
                    if self._progress_history.maxlen or self._cursor_shared
                    else self._matcher
                )
                if not matcher.accept_token(token):
                    return False
                self._matcher = matcher
                self._cursor_shared = False
                if matcher.is_terminated():
                    self.tokens_after_eos = 0
            self._progress_history.append(checkpoint)
            self._invalidate_locked()
            if self.is_constrained() and self.trigger_progress == len(
                self.trigger_token_ids
            ):
                if self._plan is not None:
                    row = self._plan.row(self._state, self._stack)
                    if (
                        int(self._plan.defaults[row]) == self._state
                        and not self._near_limit()
                    ):
                        self._loop = self._plan.loops.get(row)
                elif (resolve := getattr(self._matcher, "self_loop", None)) is not None:
                    self._loop = resolve()
                if self._loop is not None:
                    self._loop_cursor = (
                        self.trigger_progress,
                        self.bound_fired,
                        self.in_thinking,
                        self.tokens_after_eos,
                        self._state,
                        self._stack,
                        self._matcher,
                    )
            return True

    def try_accept_inactive(self, tokens: list[int]) -> bool:
        """Commit a nonnegative block only if every cursor checkpoint is identical."""
        with self._lock:
            if (
                self.tokens_after_eos >= 0
                or self._loop is not None
                or self.bound_fired
                or self.trigger_progress
                or not tokens
                or min(tokens) < 0
                or max(tokens) >= self._vocab_size
            ):
                return False
            if self.activation == sc.CONSTRAINT_ACTIVATION_AFTER_REASONING:
                if not self.in_thinking or self.thinking_end_token_id in tokens:
                    return False
            elif (
                not self.trigger_token_ids
                or self.trigger_token_ids[0] in tokens
                or self.bound_token_id in tokens
            ):
                return False
            checkpoint = (
                0, False, self.in_thinking, self.tokens_after_eos,
                self._state, self._stack, self._matcher,
            )
            self._progress_history.extend(
                [checkpoint] * min(len(tokens), self._progress_history.maxlen)
            )
            self._invalidate_locked()
            self.state_epoch += len(tokens) - 1
            return True

    def accept_tokens(self, tokens: Iterable[int]) -> int:
        count = 0
        for token in tokens:
            if not self.accept_token(token):
                break
            count += 1
        return count

    def rollback(self, steps: int) -> None:
        with self._lock:
            if not 0 <= steps <= len(self._progress_history):
                raise ValueError("constraint rollback exceeds committed window")
            if steps:
                self._deferred_token = None
            for _ in range(steps):
                (
                    self.trigger_progress,
                    self.bound_fired,
                    self.in_thinking,
                    self.tokens_after_eos,
                    self._state,
                    self._stack,
                    self._matcher,
                ) = self._progress_history.pop()
            self._invalidate_locked()

    def mark_restored(self, prior_epoch: int) -> None:
        with self._lock:
            self.state_epoch = max(self.state_epoch, prior_epoch)
            self._invalidate_locked()

    def _invalidate_locked(self):
        self.state_epoch += 1
        self._loop = None
        self._loop_cursor = None
        self._anchor = None
        self._suffix = ()
        self._suffix_complete = False

    def reset(self) -> None:
        with self._lock:
            self._deferred_token = None
            self._invalidate_locked()
            self._progress_history.clear()
            self._cursor_shared = False
            self.trigger_progress = 0
            self.bound_fired = False
            self.in_thinking = self._initial_thinking
            self.tokens_after_eos = -1
            self._state = self._plan.initial if self._plan is not None else 0
            self._stack = 0
            self._matcher = None if self._plan is not None else self._compiled.session()

    def _near_limit(self, steps: int = 0) -> bool:
        if self._plan is None or not self._plan.uses_depth_stack:
            return False
        return bool(
            self._stack
            and (self._stack.bit_length() + 1) // 2
            + self._plan.max_push * steps
            + self._vocab.max_opens
            > 255
        )

    def _plan_mask(self) -> np.ndarray:
        mask = self._plan.mask(self._state, self._stack)
        if not self._near_limit():
            return mask
        # Conservatively avoid fused opens, including pairs that have zero
        # net effect. A structural close always remains available at depth 255.
        remaining = 255 - (self._stack.bit_length() + 1) // 2
        allowed = np.zeros(mask.size * 32, dtype=np.bool_)
        allowed[: self._vocab_size] = self._vocab.open_counts <= remaining
        return mask & np.packbits(allowed, bitorder="little").view(np.int32)

    def _cursor_key(self):
        """Only fully activated immutable continuations can share a preview."""
        if self._deferred_token is not None:
            with self._lock:
                self._materialize_locked()
        if (
            self.trigger_progress < len(self.trigger_token_ids)
            or not self.is_constrained()
        ):
            return None
        if self._plan is not None:
            return self._plan, self._state, self._stack
        state = getattr(self._matcher, "state", None)
        if isinstance(state, (frozenset, int)):
            return self._compiled, state
        return None

    def _fill_uncached(self, mask, row):
        if self._deferred_token is not None:
            with self._lock:
                self._materialize_locked()
        if self.trigger_progress < len(self.trigger_token_ids):
            token = self.trigger_token_ids[self.trigger_progress]
            mask[row].zero_()
            mask[row, token >> 5] = ctypes.c_int32(1 << (token & 31)).value
            return 1, token
        if self._plan is not None:
            src = self._plan_mask()
            np.copyto(mask.numpy()[row], src, casting="no")
            return _row_stats(mask[row], self._vocab_size)
        fill_into = getattr(self._matcher, "fill_mask_into", None)
        if fill_into is not None:
            return fill_into(mask.numpy()[row])
        src = self._matcher.mask()
        np.copyto(mask.numpy()[row], src, casting="no")
        return _row_stats(mask[row], self._vocab_size)

    def fill_next_token_bitmask(self, mask: torch.Tensor, row: int = 0) -> bool:
        """Write a global mask, including any bound-forced trigger suffix."""
        anchor = self._next_mask()
        if anchor is None:
            mask[row].fill_(-1)
            return False
        mask[row].copy_(anchor[0])
        return True

    def _next_mask(self) -> torch.Tensor | None:
        with self._lock:
            self._materialize_locked()
            anchor = self._anchor
            if anchor is not None:
                full, row, _, _ = anchor
                return full if full.size(0) == 1 else full[row : row + 1]
            if self._masks_paused or not self.is_constrained():
                return None
            epoch = self.state_epoch
            generation = self._mask_generation
        with torch.inference_mode(False):
            full = torch.empty(
                (1, (self._vocab_size + 31) // 32), dtype=torch.int32, device="cpu"
            )
        count, token = self._fill_uncached(full, 0)
        with self._lock:
            if generation != self._mask_generation:
                return None
            if self.state_epoch == epoch and self._anchor is None:
                self._anchor = (full, 0, count, token)
            elif self._anchor is not None:
                cached_full, row, _, _ = self._anchor
                return (
                    cached_full
                    if cached_full.size(0) == 1
                    else cached_full[row : row + 1]
                )
        return full

    def fill_anchor(self, scratch: torch.Tensor, row: int) -> int:
        """Fill one active full-vocabulary row without retaining reusable storage."""
        if scratch.size(1) != (self._vocab_size + 31) // 32:
            raise ValueError("inconsistent grammar vocabulary")
        with self._lock:
            anchor = self._anchor
        if anchor is not None:
            src, idx, _, token = anchor
            scratch[row].copy_(src[idx])
            return token
        if not self.prepare_next_mask():
            raise RuntimeError("grammar cursor changed during anchor publication")
        with self._lock:
            if self._anchor is None:
                raise RuntimeError("grammar anchor no longer active")
            src, idx, _, token = self._anchor
        scratch[row].copy_(src[idx])
        return token

    def self_loop_prefix_len(self, tokens: np.ndarray) -> int:
        bits = self._loop
        if bits is None:
            return 0
        if (
            tokens.dtype != np.int32 or tokens.ndim != 1
            or not tokens.flags.c_contiguous
        ):
            raise ValueError("expected contiguous int32 draft")
        if len(bits) < (self._vocab_size + 7) // 8:
            raise ValueError("truncated grammar self-loop bitset")
        if _native_prefix is not None:
            return _native_prefix(
                bits, self._vocab_size, self._eos, tokens.ctypes.data, len(tokens)
            )
        for i, t in enumerate(tokens):
            t = int(t)
            if not 0 <= t < self._vocab_size or t == self._eos or not (
                bits[t >> 3] & (1 << (t & 7))
            ):
                return i
        return len(tokens)

    def detached_cursor(self):
        """Pin the committed checkpoint until the watcher can fork it."""
        with self._lock:
            self._materialize_locked()
            # Even a zero-rollback cursor must detach on its next mutation.
            if self._matcher is not None and not self._progress_history.maxlen:
                self._cursor_shared = True
            snapshot = copy(self)
            snapshot._lock = threading.Lock()
            return snapshot

    @staticmethod
    def fill_batch(
        sessions: Sequence[GrammarSession | None],
        masks: torch.Tensor | None = None,
        *,
        vocab_size: int | None = None,
        vocab_begin: int = 0,
        local_w: int | None = None,
        active: torch.Tensor | None = None,
        forced: torch.Tensor | None = None,
        popcount: torch.Tensor | None = None,
        sparse_cap: int = 0,
        row_indices: Sequence[int] | None = None,
    ) -> GrammarBatch:
        """Fill distinct sessions in one batch. Unmapped rows are untouched.

        Inactive rows allow all tokens and have count zero. The caller owns
        session mutation until return. Forced IDs precede sampler deny lists.
        """
        first = next((s for s in sessions if s is not None), None)
        if vocab_size is None:
            if first is None:
                raise ValueError("vocab_size required for an empty batch")
            vocab_size = first._vocab_size
        if not 0 < vocab_size < 2**31 or not 0 <= vocab_begin < 2**31:
            raise ValueError("invalid vocabulary")
        width = vocab_size - vocab_begin if local_w is None else local_w
        n = len(sessions)
        capacity = n if masks is None else len(masks)
        rows = None
        if row_indices is not None:
            row_indices = tuple(map(index, row_indices))
            if (
                capacity >= 2**31
                or len(row_indices) != n
                or len(set(row_indices)) != n
                or any(not 0 <= r < capacity for r in row_indices)
            ):
                raise ValueError("invalid grammar row mapping")
            rows = np.asarray(row_indices, dtype=np.int32, order="C")
            if rows.shape != (n,):
                raise ValueError("expected one index per session")
        elif n > capacity:
            raise ValueError("grammar batch exceeds output capacity")
        out = _output(capacity, width, masks, active, forced, popcount, sparse_cap)
        if not n:
            return out
        if (
            n == 1 and first is not None and first._vocab_size == vocab_size
            and not sparse_cap and not (vocab_begin % 32 or width % 32)
            and vocab_begin + width <= vocab_size and first.is_constrained()
        ):
            with first._lock:
                anchor = first._anchor
            if anchor is not None:
                # Prepared masks already carry global stats, including empty
                # support. Copy only the local shard from the retained row.
                src, idx, count, token = anchor
                dst = 0 if rows is None else int(rows[0])
                begin = vocab_begin // 32
                out.masks.numpy()[dst] = src.numpy()[idx, begin : begin + width // 32]
                out.active.numpy()[dst] = 1
                out.popcount.numpy()[dst] = count
                out.forced.numpy()[dst] = token
                return out
        full = torch.empty(
            (n, (vocab_size + 31) // 32), dtype=torch.int32, device="cpu"
        )
        known = np.empty((2, n), dtype=np.int32)
        inactive = []
        empty = []
        data = full.numpy()
        unique = {}
        leaders = np.arange(n, dtype=np.int32) if n >= 4 else None
        for i, session in enumerate(sessions):
            if session is not None and session._vocab_size != vocab_size:
                raise ValueError("inconsistent grammar vocabulary")
            if session is None or not session.is_constrained():
                inactive.append(i)
                data[i].fill(0)
                known[:, i] = (0, -1)
                continue
            if leaders is not None and (key := session._cursor_key()) is not None:
                leader = unique.setdefault(key, i)
                if leader != i:
                    leaders[i] = leader
                    with sessions[leader]._lock:
                        leader_anchor = sessions[leader]._anchor
                    if leader_anchor is not None:
                        with session._lock:
                            session._anchor = leader_anchor
                        count = leader_anchor[2]
                    else:
                        count = int(known[0, leader])
                    if not count:
                        empty.append(i)
                    continue
            with session._lock:
                anchor = session._anchor
                epoch = session.state_epoch
            if anchor is None:
                count, token = session._fill_uncached(full, i)
                # A long self-loop must not retain a whole retired batch.
                new_anchor = (
                    (full[i : i + 1].clone(), 0, count, token)
                    if n > 1 and session._loop is not None
                    else (full, i, count, token)
                )
                with session._lock:
                    if session.state_epoch == epoch and session._anchor is None:
                        session._anchor = new_anchor
                known[:, i] = count, token
            else:
                src, r, count, token = anchor
                data[i] = src.numpy()[r]
                known[:, i] = count, token
            if not count:
                empty.append(i)
        _extract(full, vocab_size, out, vocab_begin, width, rows, known, leaders)
        # An active cursor with no completion must reach the same strict
        # sampler as a nonempty mask whose intersection with bans is empty.
        if empty:
            out.active.numpy()[empty if rows is None else rows[empty]] = 1
        if inactive:
            out.masks.numpy()[inactive if rows is None else rows[inactive]] = -1
        return out

    def preview_snapshot(self) -> GrammarSession:
        """Read trigger progress on the watcher before forking an active cursor."""
        with self._lock:
            if not self.is_constrained() and self._progress_history.maxlen:
                # Committed mutations replace persistent matcher checkpoints.
                # The watcher may only query activation or fork this snapshot.
                return copy(self)
        return self.fork(preview=True)

    def fork(self, *, preview: bool = False) -> GrammarSession:
        with self._lock:
            self._materialize_locked()
            other = copy(self)
            other._lock = threading.Lock()
            other._progress_history = deque(
                maxlen=0 if preview else self._progress_history.maxlen
            )
            other._bitmask_dev = None
            other._cursor_shared = False
            if self._matcher is not None:
                other._matcher = self._matcher.fork()
            return other

    def peek_forced_token(self) -> int:
        if self._plan is not None and self.is_constrained() and not self._near_limit():
            if self.trigger_progress < len(self.trigger_token_ids):
                return self.trigger_token_ids[self.trigger_progress]
            row = self._plan.row(self._state, self._stack)
            if self._plan.row_has_guards(row):
                return -1
            return int(self._plan.forced[self._plan.mask_ids[row]])
        with self._lock:
            anchor = self._anchor
        if anchor is None:
            if self._next_mask() is None:
                return -1
            with self._lock:
                anchor = self._anchor
            if anchor is None:
                return -1
        return anchor[3]

    def peek_forced_suffix(self, max_k: int) -> list[int]:
        if max_k <= 0 or self._suffix_complete or len(self._suffix) >= max_k:
            return list(self._suffix[: max(0, max_k)])
        token = self.peek_forced_token()
        if token < 0:
            self._suffix_complete = True
            return []
        if max_k == 1:
            return [token]
        preview = self.fork(preview=True)
        forced = []
        while token >= 0 and preview.accept_token(token):
            forced.append(token)
            if len(forced) == max_k:
                break
            token = preview.peek_forced_token()
        self._suffix = tuple(forced)
        self._suffix_complete = len(forced) < max_k
        return forced

    def apply_bitmask(
        self, logits: torch.Tensor, *, inplace: bool = False
    ) -> torch.Tensor:
        mask = self._next_mask()
        if mask is None:
            return logits
        if logits.is_cuda:
            if self._bitmask_dev is None or self._bitmask_dev.device != logits.device:
                self._bitmask_dev = torch.empty_like(mask, device=logits.device)
            self._bitmask_dev.copy_(mask, non_blocking=True)
            mask = self._bitmask_dev
        scores = logits.float()
        if not inplace and scores is logits:
            scores = scores.clone()
        cols = torch.arange(self._vocab_size, device=scores.device)
        denied = ((mask[0, cols >> 5] >> (cols & 31)) & 1) == 0
        scores[: self._vocab_size].masked_fill_(denied, -torch.inf)
        return scores


def is_device_plan_slot(st) -> bool:
    """Identify a Plan cursor. device_plan(steps) checks current headroom."""
    return getattr(st.grammar_matcher, "_plan", None) is not None


class HybridGrammarSlots(SlotTable):
    """Replicate Plan cursors while keeping host cursors on the arena owner."""

    def _bind_follower(self, st, engine):
        manager = engine._ensure_grammar_manager()
        if manager is None:
            raise ValueError("constraint compiler unavailable")
        session = manager.try_create_device_plan_session(
            st.constraint,
            in_thinking=st.in_thinking,
            thinking_end_token_id=st.thinking_end_token_id,
        )
        if session is not None:
            session._replica = True
            st.set_grammar_matcher(session)
            st.custom_state["initial_grammar_epoch"] = session.state_epoch

    def install(self, st):
        # A device-plan import needs a validated cursor on every rank.
        if self._arena is not None and is_device_plan_slot(st):
            st.grammar_matcher._shared_only = (
                st.grammar_matcher._shared_only
                or (st.staged_inactive and not st.custom_state.get("replicated_cut"))
                or st.grammar_matcher._used_fallback
            )
        super().install(st)


@dataclass(slots=True)
class _CompileInfo:
    # A shared Plan can serve as a primary and a fallback simultaneously.
    used_fallback: bool = False


class GrammarManager:
    """Compiles, caches, and applies batched overlapped structured-output grammars."""

    def __init__(
        self,
        vocab,
        *,
        cache_capacity: int = _DEFAULT_CACHE_CAPACITY,
        max_rollback_tokens: int = _DEFAULT_MAX_ROLLBACK_TOKENS,
        compile_workers: int | None = None,
        lease_clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.vocab = vocab
        self._backend = vocab.grammar_backend or GrammarBackend()
        self._vocab_size = vocab.vocab_size
        self._bitmask_words = (self._vocab_size + 31) // 32
        self.cache_limit_bytes = max(
            0, env_int("KEEL_CONSTRAINT_CACHE_LIMIT_BYTES", 512 << 20)
        )
        self.cache_bytes = 0
        self._cache_capacity = max(1, int(cache_capacity))
        self._queue_limit = 2 * self._cache_capacity
        self.compile_timeout_s = compile_timeout()
        self._max_rollback_tokens = int(max_rollback_tokens)
        self._cache: OrderedDict[tuple, tuple[Any, int, bool]] = OrderedDict()
        self._pending: dict[tuple, tuple[Future[Any], _CompileInfo]] = {}
        self._plan_jobs: dict[tuple, Future] = {}
        self._lease_clock = lease_clock
        self._leases = OrderedDict()
        self._installed: dict[tuple, bytes] = {}
        self._lease_bytes = 0
        self._lease_limit = env_int("KEEL_GRAMMAR_LEASE_BYTES", 4 << 30)
        self._warming: dict[tuple, Future] = {}
        self._plan_digests = weakref.WeakKeyDictionary()
        self._host_specs = OrderedDict()
        self._mask_jobs: set[Future] = set()
        self._warm_status: OrderedDict[tuple, bool] = OrderedDict()
        self._warm_replays: dict[tuple, set[tuple[int, ...]]] = {}
        self._cache_lock = threading.Lock()
        self._shutdown = threading.Event()
        self._closed = False
        self._warmup = ()
        if compile_workers is None:
            compile_workers = env_int("KEEL_GRAMMAR_COMPILE_WORKERS", 4)
        self._warm_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="keel-constraint-warm",
        )
        self._compile_pool = ThreadPoolExecutor(
            max_workers=max(1, int(compile_workers)),
            thread_name_prefix="keel-constraint",
        )
        self._install_pool = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="keel-constraint-install",
        )
        self._prepare_pool = ThreadPoolExecutor(
            max_workers=max(1, int(compile_workers)),
            thread_name_prefix="keel-constraint-prep",
        )

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def bitmask_words(self) -> int:
        return self._bitmask_words

    @classmethod
    def from_model_dir(
        cls, model_dir, vocab_size: int, *, vocab_type: type[Vocab] = Vocab,
        **vocab_options,
    ) -> GrammarManager:
        return cls(
            vocab_type.from_tokenizer_json(
                Path(model_dir) / "tokenizer.json", vocab_size=int(vocab_size),
                **vocab_options,
            )
        )

    def warmup(
        self, *, replica_only: bool = False, warm_xgrammar: bool = False
    ) -> None:
        """Overlap immutable lexical table construction with model loading."""
        self._warmup = (self.prefetch_constraint({"type": "json_object"}),)
        if warm_xgrammar and not replica_only:
            def warm_matcher():
                _xgrammar_info(self.vocab.decoded_tokens, self.vocab.eos_id)
                _fingerprint(self.vocab)
                _compiler_type_digest(_XCompiled)

            self._warmup += (self._compile_pool.submit(warm_matcher),)
        if self._backend.warmup is not None:

            def warm_backend():
                with manager_scope(self._shutdown):
                    self._backend.warmup(self.vocab, replica_only)

            self._warmup += (self._compile_pool.submit(warm_backend),)

    def finish_warmup(self) -> None:
        for work in self._warmup:
            work.result()
        self._warmup = ()

    def _compile_xgrammar(self, kind, payload):
        return _XCompiled(self.vocab, kind, payload)

    def _compile_language(self, kind: str, payload: str, *, plan_only: bool):
        if kind == "json_object" and not payload:
            return compile_json_object(self.vocab)
        if kind == "json_schema":
            schema = json.loads(payload)
            check_schema(schema)
            if not isinstance(schema, dict):
                raise ValueError("expected a JSON schema object")
            result = compile_json_schema(
                self.vocab, schema,
                host_factory=None if plan_only else self._backend.schema_host,
            )
            if result is not None or plan_only:
                return result
            return self._compile_xgrammar(kind, payload)
        if kind in ("grammar", "ebnf", "regex", "structural_tag"):
            if plan_only:
                return None
            kind = "grammar" if kind == "ebnf" else kind
            return self._compile_xgrammar(kind, payload)
        if self._backend.compile_payload is not None:
            return self._backend.compile_payload(
                self.vocab, kind, payload, plan_only=plan_only
            )
        return None

    def _compile(self, kind: str, payload: str):
        compiled = self._compile_language(kind, payload, plan_only=False)
        if compiled is None:
            raise ValueError(f"unsupported constraint format or payload {kind!r}")
        return compiled

    @staticmethod
    def _compile_key(constraint: dict):
        fallback = constraint.get("fallback")
        backup = (fallback["type"], fallback.get("payload", "")) if fallback else None
        return constraint["type"], constraint.get("payload", ""), backup

    def timeout_for(self, kind: str) -> float:
        limit = self._backend.compile_limits.get(kind, self.compile_timeout_s)
        return min(self.compile_timeout_s, limit)

    def prefetch_constraint(self, constraint: dict) -> Future[Any]:
        """Coalesce compilation by exact semantics, even across different triggers."""
        return self._prefetch_compilation(self._compile_key(constraint))[0]

    def compile_program(self, spec: dict) -> bytes:
        """Apply the binding fallback policy on a preprocessing lane."""
        from .grammar_codec import export_compiled

        job, info = self._prefetch_compilation(self._compile_key(spec))
        program = job.result(timeout=self.timeout_for(spec["type"]))
        return export_compiled(self.vocab, spec, program, info.used_fallback)

    def _prefetch_compilation(self, key) -> tuple[Future[Any], _CompileInfo]:
        info = _CompileInfo()
        kind, payload, backup = key

        queued_at = time.monotonic_ns()
        deadline = time.monotonic() + self.timeout_for(key[0])

        def compile_one():
            started = time.monotonic_ns()
            cpu_start = time.thread_time_ns()
            try:
                with manager_scope(self._shutdown), compile_budget(deadline):
                    try:
                        result = self._compile(kind, payload)
                    except CompileLimit:
                        raise
                    except ValueError:
                        if backup is None:
                            raise
                        check_budget()
                        fallback = self._backend.compile_fallback
                        result = (
                            fallback(self.vocab, kind, *backup) if fallback else None
                        )
                        if result is None:
                            result = self._compile(*backup)
                        info.used_fallback = True
            finally:
                finished = time.monotonic_ns()
                if finished - queued_at >= 100_000_000:
                    logger.warning(
                        "Slow grammar compilation pid=%d queue_us=%d compile_us=%d "
                        "thread_cpu_us=%d kind=%s bytes=%d",
                        os.getpid(),
                        (started - queued_at) // 1000,
                        (finished - started) // 1000,
                        (time.thread_time_ns() - cpu_start) // 1000,
                        kind, len(payload.encode()),
                    )
            self._cache_compiled(key, result, info.used_fallback)
            return result

        def retire(future):
            with self._cache_lock:
                pending = self._pending.get(key)
                if pending is not None and pending[0] is future:
                    self._pending.pop(key, None)

        with self._cache_lock:
            if self._closed:
                closed = Future()
                closed.set_exception(RuntimeError("grammar manager closed"))
                return closed, info
            cached = self._lookup(key)
            if cached is not None:
                if key in self._cache:
                    self._cache.move_to_end(key)
                ready = Future()
                ready.set_result(cached[0])
                return ready, _CompileInfo(cached[2])
            pending = self._pending.get(key)
            if pending is not None and not pending[0].done():
                return pending
            if len(self._pending) >= self._queue_limit:
                full = Future()
                full.set_exception(RuntimeError("grammar compile queue full"))
                return full, info
            try:
                job = self._compile_pool.submit(compile_one)
            except RuntimeError as exc:
                job = Future()
                job.set_exception(exc)
                return job, info
            self._pending[key] = (job, info)
        # Already-completed futures invoke callbacks inline.
        job.add_done_callback(retire)
        return job, info

    @staticmethod
    def _entry_size(key, result):
        _, payload, backup = key
        size = getattr(result, "memory_size_bytes", None)
        if callable(size):
            size = size()
        if not size:
            size = (
                sum(
                    t.nbytes
                    for t in vars(result).values()
                    if isinstance(t, np.ndarray)
                )
                if hasattr(result, "__dict__")
                else 0
            )
        size += len(payload.encode("utf-8")) + 64
        if backup is not None:
            size += len(backup[1].encode("utf-8"))
        return size

    def _expire_leases(self, now):
        while self._leases:
            deadline, entry = next(iter(self._leases.values()))
            if deadline > now:
                break
            key, _ = self._leases.popitem(last=False)
            self._installed.pop(key, None)
            self._lease_bytes -= entry[1]

    def _lookup(self, key, *, replica=False):
        """Look up an immutable program under the cache lock."""
        self._expire_leases(self._lease_clock())
        if key in self._leases:
            entry = self._leases[key][1]
            if replica or entry[0] is not None:
                return entry
        return self._cache.get(key)

    def _renew_lease(self, key, entry):
        self._leases[key] = (self._lease_clock() + _ADMISSION_LEASE_SECONDS, entry)
        self._leases.move_to_end(key)

    def _lease(self, key, program, fallback=False, digest=None):
        # Multiple admissions can share one key, and cancelled tickets may
        # never bind. A lease covers all waiters independently of LRU churn.
        if isinstance(program, Plan):
            self.plan_digest(program)
        # Host programs can allocate masks and intern states during replay.
        # Sample their size after warming, outside the manager lock.
        warmed_size = (
            self._entry_size(key, program)
            if callable(getattr(program, "warm_initial_mask", None))
            else 0
        )
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("grammar manager closed")
            self._expire_leases(self._lease_clock())
            previous = self._leases.get(key)
            # Acquire identifies a ready lease by declaration alone. Never
            # replace an admitted program with a different fallback choice.
            if previous and (
                (previous[1][0] is not program and previous[1][2] != fallback)
                or (digest and self._installed.get(key) not in (None, digest))
            ):
                raise ValueError("conflicting constraint admissions")
            entry = previous[1] if previous else self._cache.get(key)
            if entry is None or entry[0] is not program:
                entry = (program, warmed_size or self._entry_size(key, program), fallback)
            elif warmed_size > entry[1]:
                entry = (program, warmed_size, fallback)
            total = self._lease_bytes + entry[1] - (previous[1][1] if previous else 0)
            if not previous and len(self._leases) >= 1024:
                raise RuntimeError("grammar admission lease capacity exhausted: keys")
            if total > self._lease_limit:
                raise RuntimeError("grammar admission lease capacity exhausted: bytes")
            if digest:
                self._installed[key] = digest
            elif previous and previous[1][0] is not program:
                self._installed.pop(key, None)
            self._renew_lease(key, entry)
            self._lease_bytes = total
        return program

    def _cache_compiled(self, key, result, used_fallback=False):
        size = self._entry_size(key, result)
        with self._cache_lock:
            if (
                not self._closed and key not in self._cache
                and size <= self.cache_limit_bytes
            ):
                self._cache[key] = (result, size, used_fallback)
                self.cache_bytes += size
                while (
                    self.cache_bytes > self.cache_limit_bytes
                    or len(self._cache) > self._cache_capacity
                ):
                    evicted, (_, removed, _) = self._cache.popitem(last=False)
                    for replay in self._warm_replays.pop(evicted, ()):
                        del self._warm_status[evicted, replay]
                    self.cache_bytes -= removed

    def _remember_warm_status(self, key, replay, in_loop):
        # Both indexes are protected by the cache lock. Eviction touches only
        # the replay variants of the program being discarded.
        self._warm_status[key, replay] = in_loop
        self._warm_replays.setdefault(key, set()).add(replay)
        if len(self._warm_status) > self._cache_capacity:
            (old_key, old_replay), _ = self._warm_status.popitem(last=False)
            variants = self._warm_replays[old_key]
            variants.remove(old_replay)
            if not variants:
                del self._warm_replays[old_key]

    def plan_digest(self, plan):
        """Compare replicated mask, transition and guard tables once per Plan."""
        with self._cache_lock:
            cached = self._plan_digests.get(plan)
        if cached is not None:
            return cached
        h = hashlib.blake2b(digest_size=16)
        h.update(str(plan.initial).encode())
        for tables in (plan, plan.bitmap):
            if tables is not None:
                for name, data in sorted(vars(tables).items()):
                    if isinstance(data, np.ndarray):
                        h.update(repr((name, data.shape, data.dtype.str)).encode())
                        h.update(data)
        with self._cache_lock:
            return self._plan_digests.setdefault(plan, h.digest())

    def _compile_device_plan(self, kind, payload):
        """Probe finite plans without constructing a host matcher on followers."""
        compiled = self._compile_language(kind, payload, plan_only=True)
        return compiled if isinstance(compiled, Plan) else None

    def _probe_plan(self, key):
        try:
            with manager_scope(self._shutdown):
                plan = self._compile_device_plan(*key[:2])
        except CompileLimit:
            raise
        except ValueError:
            plan = None
        check_budget()
        if plan is not None:
            self._cache_compiled(key, plan)
        else:
            with self._cache_lock:
                if not self._closed and self.cache_limit_bytes:
                    self._host_specs[key] = None
                    if len(self._host_specs) > self._cache_capacity:
                        self._host_specs.popitem(last=False)
        return plan

    def prefetch_device_plan(self, spec) -> Future | None:
        """Speculatively link a follower Plan without creating a host cursor."""
        key = self._compile_key(spec)

        deadline = time.monotonic() + self.timeout_for(key[0])

        def probe():
            with compile_budget(deadline):
                plan = self._probe_plan(key)
            self._lease(key, plan)
            return plan

        with self._cache_lock:
            if self._closed:
                raise RuntimeError("grammar manager closed")
            if key in self._plan_jobs:
                return self._plan_jobs[key]
            cached = self._lookup(key, replica=True)
            if key in self._leases:
                self._renew_lease(key, cached)
                return None
            if len(self._plan_jobs) >= max(128, self._cache_capacity):
                raise RuntimeError("replica compile queue full")
            if cached is not None or key in self._host_specs:
                plan = cached[0] if cached is not None else None
                job = self._compile_pool.submit(
                    self._lease, key, plan, cached[2] if cached else False
                )
            else:
                job = self._compile_pool.submit(probe)
            self._plan_jobs[key] = job

        def retire(done):
            with self._cache_lock:
                self._plan_jobs.pop(key, None)

        job.add_done_callback(retire)
        return job

    def bind_admitted(self, st, *, follower):
        """Consume a ready admission without running compiler work on Step."""
        if st.grammar_matcher is not None:
            raise ValueError("constraint cursor already bound")
        key = self._compile_key(st.constraint)
        with self._cache_lock:
            if self._closed:
                raise ValueError("grammar manager closed")
            now = self._lease_clock()
            lease = self._leases.get(key)
            self._expire_leases(now)
            if lease is None:
                raise ValueError("constraint has no active admission lease")
            if lease[0] <= now:
                raise ValueError("constraint admission lease expired")
            program, _, fallback = lease[1]
        replicated = isinstance(program, Plan) and not fallback
        if not follower or replicated:
            if program is None:
                raise ValueError("missing owner grammar")
            session = self._bind_session(
                st.constraint, program, used_fallback=fallback,
                in_thinking=st.in_thinking,
                thinking_end_token_id=st.thinking_end_token_id,
            )
            session._replica = follower
            st.set_grammar_matcher(session)
            st.custom_state["initial_grammar_epoch"] = session.state_epoch
        return self.plan_digest(program) if replicated else b"host"

    def try_create_device_plan_session(self, spec, **kwargs):
        """Bind a primary Plan without constructing a host program or matcher."""
        if not spec:
            return None
        key = self._compile_key(spec)
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("grammar manager closed")
            if key in self._host_specs:
                self._host_specs.move_to_end(key)
                return None
            job = self._plan_jobs.get(key)
            cached = self._lookup(key, replica=True)
            if cached is not None:
                if key in self._cache:
                    self._cache.move_to_end(key)
                if not isinstance(cached[0], Plan) or cached[2]:
                    return None
        if cached is None:
            # A pending replica must resolve to the same path as the owner.
            if job is None:
                with compile_budget(time.monotonic() + self.timeout_for(key[0])):
                    plan = self._probe_plan(key)
            else:
                try:
                    plan = job.result(timeout=self.timeout_for(key[0]))
                except TimeoutError as exc:
                    raise CompileLimit("replica binding timed out") from exc
            if plan is None:
                return None
        else:
            plan = cached[0]
        return self._bind_session(spec, plan, **kwargs)

    def create_session(
        self,
        constraint: dict[str, Any] | None,
        *,
        max_rollback_tokens: int | None = None,
        in_thinking: bool = False,
        thinking_end_token_id: int | None = None,
    ) -> GrammarSession | None:
        if not constraint:
            return None
        # Compilation is a binding operation. All ranks must bind the same
        # plan before they can participate in any conditional token exchange.
        key = self._compile_key(constraint)
        with self._cache_lock:
            if self._closed:
                raise RuntimeError("grammar manager closed")
            cached = self._lookup(key)
            if key in self._cache:
                self._cache.move_to_end(key)
        # A cache hit needs no Future allocation or completion notification.
        if cached is None:
            job, info = self._prefetch_compilation(key)
            try:
                compiled = job.result(timeout=self.timeout_for(key[0]))
            except TimeoutError as exc:
                raise CompileLimit("grammar binding timed out") from exc
            used_fallback = info.used_fallback
        else:
            compiled, _, used_fallback = cached
        return self._bind_session(
            constraint, compiled, max_rollback_tokens=max_rollback_tokens,
            used_fallback=used_fallback,
            in_thinking=in_thinking, thinking_end_token_id=thinking_end_token_id,
        )

    def _bind_session(
        self, constraint, compiled, *, max_rollback_tokens=None, used_fallback=False,
        in_thinking=False, thinking_end_token_id=None,
    ):
        session = GrammarSession(
            compiled,
            self.vocab,
            max_rollback_tokens=self._max_rollback_tokens
            if max_rollback_tokens is None
            else max_rollback_tokens,
            activation=constraint.get("activation", sc.CONSTRAINT_ACTIVATION_IMMEDIATE),
            trigger_token_ids=constraint.get("trigger_token_ids", ()),
            bound_token_id=constraint.get("bound_token_id"),
            in_thinking=in_thinking,
            thinking_end_token_id=thinking_end_token_id,
        )

        session._constraint = constraint
        session._used_fallback = used_fallback
        return session

    def fence_masks(self):
        with self._cache_lock:
            jobs = tuple(self._mask_jobs)
        for job in jobs:
            if not job.cancelled():
                job.result(timeout=30)

    def export_compile(self, spec, future):
        """Checkpoint auxiliary compilation before a session can be bound."""
        status, error = "pending", None
        if future.done():
            try:
                future.result()
                status = "compiled"
            except Exception as exc:
                status, error = "error", str(exc)[:4096]
        spec = _spec(spec)
        return portable.seal(dict(
            spec=spec, compile_status=status, error=error,
            cache_digest=portable.digest(self._compile_key(spec)),
            vocab=_fingerprint(self.vocab),
            compiler_abi=1, build=_compiler_digest(self),
        ), portable.MAX_GRAMMAR)

    def import_compile(self, record):
        portable.verify(record, portable.MAX_GRAMMAR)
        spec = record["spec"]
        if (
            record["vocab"] != _fingerprint(self.vocab)
            or record["compiler_abi"] != 1 or record["build"] != _compiler_digest(self)
            or record["cache_digest"] != portable.digest(self._compile_key(spec))
        ):
            raise ValueError("incompatible compile identity")
        if record["compile_status"] == "error":
            raise ValueError("terminal compilation error: " + record["error"])
        if record["compile_status"] not in ("pending", "compiled"):
            raise ValueError("unknown compile status")
        return self.prefetch_constraint(spec)

    def fill_batch(self, sessions, masks=None, **kwargs) -> GrammarBatch:
        return GrammarSession.fill_batch(
            sessions, masks, vocab_size=self._vocab_size, **kwargs
        )

    def has_cached_constraint(self, constraint: dict) -> bool:
        key = self._compile_key(constraint)
        with self._cache_lock:
            return self._lookup(key) is not None

    def prefetch_constraint_warm(
        self, constraint: dict, replay_tokens: Sequence[int] = ()
    ) -> Future[Any]:
        """Compile constraint asynchronously and pre-warm host-cursor initial mask."""
        fut = self.prefetch_constraint_warm_status(constraint, replay_tokens)
        out: Future[Any] = Future()

        def _unwrap(done: Future[tuple[Any, bool]]) -> None:
            if done.cancelled():
                out.cancel()
                return
            if not out.set_running_or_notify_cancel():
                return
            exc = done.exception()
            if exc is not None:
                out.set_exception(exc)
            else:
                out.set_result(done.result()[0])

        fut.add_done_callback(_unwrap)
        return out

    def _prefetch_install(self, key, spec, source, follower, deadline):
        """Verify each program once per live admission, independently of local jobs."""
        from .grammar_codec import install_program

        pending_key = (key, source.digest, follower)
        info = _CompileInfo()

        def install():
            with compile_budget(deadline):
                program, info.used_fallback = install_program(
                    self, source, spec, follower=follower
                )
            return program

        def retire(done):
            with self._cache_lock:
                pending = self._pending.get(pending_key)
                if pending is not None and pending[0] is done:
                    self._pending.pop(pending_key, None)

        with self._cache_lock:
            if self._closed:
                raise RuntimeError("grammar manager closed")
            cached = self._lookup(key, replica=follower)
            if cached is not None and self._installed.get(key) == source.digest:
                job = Future()
                job.set_result(cached[0])
                return job, _CompileInfo(cached[2])
            if pending_key in self._pending:
                return self._pending[pending_key]
            if len(self._pending) >= self._queue_limit:
                raise RuntimeError("grammar install queue full")
            job = self._install_pool.submit(install)
            self._pending[pending_key] = (job, info)
        job.add_done_callback(retire)
        return job, info

    def prefetch_constraint_warm_status(
        self, constraint: dict, replay_tokens: Sequence[int] = (),
        *, source=None, follower=False,
    ) -> Future[tuple[Any, bool]]:
        """Admit a local or pooled program and warm its host-cursor mask."""
        replay = tuple(int(t) for t in replay_tokens)
        immediate = (
            constraint.get("activation", sc.CONSTRAINT_ACTIVATION_IMMEDIATE)
            == sc.CONSTRAINT_ACTIVATION_IMMEDIATE
        )

        ready: Future[tuple[Any, bool]] = Future()
        key = self._compile_key(constraint)
        deadline = time.monotonic() + self.timeout_for(key[0])
        digest = source.digest if source else None
        variant = (replay, digest, follower)
        prefix = (key, variant)
        with self._cache_lock:
            cached = self._lookup(key, replica=follower)
            if (
                cached is not None
                and prefix in self._warm_status
                and self._installed.get(key) == digest
            ):
                if key in self._cache:
                    self._cache.move_to_end(key)
                self._warm_status.move_to_end(prefix)
                if key in self._leases:
                    self._renew_lease(key, cached)
                    ready.set_result((cached[0], immediate and self._warm_status[prefix]))
                    return ready
            shared = self._warming.get(prefix)
            leader = shared is None
            if leader:
                # One cold compile can fan out into many different replays.
                if len(self._warming) >= self._queue_limit:
                    ready.set_exception(RuntimeError("grammar replay queue full"))
                    return ready
                shared = self._warming[prefix] = Future()

        # Activation and cancellation belong to the ticket. The immutable
        # replay mask can be shared even across distinct trigger policies.
        def deliver(done):
            if done.cancelled():
                ready.cancel()
            elif ready.set_running_or_notify_cancel():
                try:
                    program, loop = done.result()
                except BaseException as exc:
                    ready.set_exception(exc)
                else:
                    ready.set_result((program, immediate and loop))

        if leader:
            def retire(done):
                with self._cache_lock:
                    self._warming.pop(prefix, None)

            shared.add_done_callback(retire)
        shared.add_done_callback(deliver)
        if not leader:
            return ready
        try:
            if source is None:
                base_fut, info = self._prefetch_compilation(key)
            else:
                base_fut, info = self._prefetch_install(
                    key, constraint, source, follower, deadline
                )
        except Exception as exc:
            shared.set_exception(exc)
            return ready

        def finish(done: Future) -> None:
            if done.cancelled():
                shared.cancel()
                return
            if not shared.set_running_or_notify_cancel():
                return
            try:
                compiled = done.result()
                warm = getattr(compiled, "warm_initial_mask", None)
                with compile_budget(deadline):
                    in_loop = warm is not None and bool(warm(replay))
                self._lease(key, compiled, info.used_fallback, digest)
                with self._cache_lock:
                    entry = self._cache.get(key)
                    if not self._closed and (
                        digest or (entry is not None and entry[0] is compiled)
                    ):
                        self._remember_warm_status(key, variant, in_loop)
                shared.set_result((compiled, in_loop))
            except BaseException as exc:
                shared.set_exception(exc)

        # A cold compile completes on a worker. A cache hit can invoke the
        # callback inline on the coordinator, where warming must never run.
        def compiled(done: Future) -> None:
            if done.cancelled() or done.exception() is not None:
                finish(done)
                return
            try:
                task = self._track_mask_job(self._warm_pool.submit(finish, done))
            except RuntimeError as exc:
                if shared.set_running_or_notify_cancel():
                    shared.set_exception(exc)
            else:
                task.add_done_callback(
                    lambda f: shared.cancel() if f.cancelled() else None
                )

        base_fut.add_done_callback(compiled)
        return ready

    def submit_prepare_mask(
        self, session: GrammarSession, expected_epoch: int
    ) -> Future[bool]:
        """Pre-compute next host-cursor mask off the hot path without holding the GIL."""
        with self._cache_lock:
            if self._closed:
                closed = Future()
                closed.set_result(False)
                return closed
        with session._lock:
            if session._masks_paused:
                ready = Future()
                ready.set_result(False)
                return ready
            if (
                session.is_terminated()
                or not session.is_constrained()
                or session._anchor is not None
                or session.state_epoch != expected_epoch
            ):
                ready = Future()
                ready.set_result(
                    not session.is_terminated()
                    and session.state_epoch == expected_epoch
                )
                return ready
            return self._track_mask_job(
                self._prepare_pool.submit(
                    session.prepare_next_mask, expected_epoch, session._mask_generation
                )
            )

    def _track_mask_job(self, job: Future) -> Future:
        def retire(done):
            with self._cache_lock:
                self._mask_jobs.discard(done)

        with self._cache_lock:
            self._mask_jobs.add(job)
        job.add_done_callback(retire)
        return job

    def busy(self) -> bool:
        with self._cache_lock:
            return bool(
                self._pending or self._plan_jobs or self._mask_jobs or self._warming
            )

    def close(self) -> None:
        # Stop submissions before cancellation callbacks reacquire the cache lock.
        with self._cache_lock:
            if self._closed:
                return
            self._closed = True
            self._shutdown.set()
            self._warmup = ()
            self._cache.clear()
            self._host_specs.clear()
            self._leases.clear()
            self._installed.clear()
            self._lease_bytes = 0
            self._warm_status.clear()
            self._warm_replays.clear()
            self.cache_bytes = 0
        self._compile_pool.shutdown(wait=False, cancel_futures=True)
        self._warm_pool.shutdown(wait=False, cancel_futures=True)
        self._install_pool.shutdown(wait=False, cancel_futures=True)
        self._prepare_pool.shutdown(wait=False, cancel_futures=True)
        if self._backend.close is not None:
            with manager_scope(self._shutdown):
                self._backend.close(self.vocab)


@dataclass(slots=True)
class SoMaskBuffer:
    bitmask_pin: torch.Tensor
    row_mask_pin: torch.Tensor
    forced_tokens_pin: torch.Tensor
    pinned_draft_in: torch.Tensor
    draft_ready_seq: torch.Tensor
    bitmask_ready_seq: torch.Tensor
    draft_step_seq_dev: torch.Tensor
    worker: Future[None] | None = None
    error: BaseException | None = None
    cancelled: _Cancellation = field(default_factory=_Cancellation)
    retired: Future[None] | None = None
    published: torch.cuda.Event | None = None

    def draft_args(self) -> dict[str, torch.Tensor]:
        return dict(
            pinned_draft_out=self.pinned_draft_in,
            pinned_draft_ready_seq=self.draft_ready_seq,
            draft_step_seq_dev=self.draft_step_seq_dev,
        )


class OverlappedSoMaskRing:
    """Rotating host masks. Consumers must retire a slot before its next reuse."""

    @torch.inference_mode(False)
    def __init__(
        self,
        cap: int,
        shard_words: int,
        max_reqs: int,
        *,
        pin_memory: bool = True,
        worker_core: int | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        if min(cap, shard_words, max_reqs) <= 0:
            raise ValueError("invalid mask ring dimensions")
        pin = pin_memory and torch.cuda.is_available()

        def allocate(shape, dtype):
            return torch.zeros(shape, dtype=dtype, device="cpu", pin_memory=pin)

        self.slots = tuple(
            SoMaskBuffer(
                allocate((cap, shard_words), torch.int32),
                allocate(cap, torch.uint8),
                allocate(cap, torch.int32),
                allocate((max_reqs, 5), torch.int32),
                allocate(1, torch.uint64),
                allocate(1, torch.uint64),
                allocate(1, torch.uint64),
            )
            for _ in range(RING_SLOTS)
        )
        # Pair the GPU system-scope store/load with aligned host acquire/release.
        self._load = _load
        self._store = _store
        self._closed = threading.Event()
        self._lock = threading.Lock()
        self._watch_threads = set()
        self._timeout = max(0.0, timeout_s)
        self._last_seq = 0
        cores = sorted(os.sched_getaffinity(0))
        core = cores[-1] if worker_core is None else worker_core
        if core not in cores:
            raise ValueError("mask worker core outside process affinity")

        def bind_worker(affinity):
            self._watch_threads.add(threading.current_thread())
            try:
                os.sched_setaffinity(0, affinity)
            except OSError:
                logger.warning("Could not set grammar worker affinity")

        self._watcher = ThreadPoolExecutor(
            max_workers=RING_SLOTS,
            initializer=bind_worker,
            initargs=({core} if worker_core is not None else set(cores),),
            thread_name_prefix="keel-constraint-watch",
        )

    def slot_for(self, step_seq: int) -> SoMaskBuffer:
        return self.slots[step_seq & RING_MASK]

    @contextmanager
    def _producer(self, step_seq):
        # Future.result() on worker can return before Verify's callbacks.
        # Let callbacks take the lock (including close) while draining them.
        buf = self.slot_for(step_seq)
        while True:
            with self._lock:
                retired = buf.retired
                if retired is None or retired.done():
                    yield
                    return
                if threading.current_thread() in self._watch_threads or (
                    not buf.worker.done()
                    and not buf.cancelled.is_set()
                    and self._load(buf.bitmask_ready_seq.data_ptr())
                    < self._load(buf.draft_step_seq_dev.data_ptr())
                ):
                    raise RuntimeError("mask ring slot still in flight")
            retired.result()

    def _begin(
        self, step_seq: int, count: int, rows: int, vocab_begin: int, local_w: int,
        *, arena: SharedVerifyGrammarArena | None = None,
    ) -> SoMaskBuffer:
        buf = self.slot_for(step_seq)
        if (
            self._closed.is_set()
            or not self._last_seq < step_seq < 1 << 64
            or count > len(buf.pinned_draft_in)
            or rows > len(buf.bitmask_pin)
            or not 0 <= vocab_begin < 2**31
            or not 0 < local_w < 2**31
            or (local_w + 31) // 32 != buf.bitmask_pin.shape[1]
        ):
            raise ValueError("invalid mask ring step or shape")
        if buf.retired is not None:
            buf.retired.result()
            buf.retired = None
        buf.worker = None
        if buf.published is not None and not buf.published.query():
            # A timed-out watcher does not imply that the GPU has retired.
            buf.published.synchronize()
        buf.error = None
        # A late cancellation through an old handle must not target the new wait.
        buf.cancelled = _Cancellation()
        self._last_seq = step_seq
        self._store(buf.draft_step_seq_dev.data_ptr(), step_seq, 3)
        if arena is not None:
            arena.clear_active_rows(step_seq & RING_MASK)
            arena.prefixes[step_seq & RING_MASK].fill(0)
        buf.row_mask_pin.zero_()
        buf.forced_tokens_pin.fill_(-1)
        return buf

    def _anchors(self, buf, states, offsets, start, width):
        sessions = [st.grammar_matcher for st in states]
        first = next((s for s in sessions if s is not None), None)
        if first is None:
            return
        result = GrammarSession.fill_batch(
            sessions,
            buf.bitmask_pin,
            active=buf.row_mask_pin,
            forced=buf.forced_tokens_pin,
            row_indices=offsets,
            vocab_begin=start,
            local_w=width,
        )
        forced = result.forced.numpy()
        for i in np.flatnonzero(forced[offsets] >= 0):
            row = offsets[i]
            if not states[i].allows_grammar_hint(int(forced[row])):
                forced[row] = -1

    def fill_active_batch(
        self, step_seq: int, slot_states: Sequence[Any], vocab_begin: int, local_w: int
    ) -> SoMaskBuffer:
        with self._producer(step_seq):
            buf = self._begin(
                step_seq, len(slot_states), len(slot_states), vocab_begin, local_w
            )
            self._anchors(
                buf, slot_states, list(range(len(slot_states))), vocab_begin, local_w
            )
            self._store(buf.bitmask_ready_seq.data_ptr(), step_seq, 3)
            return buf

    def arm_next_verify_overlap(
        self, slot_states, qlen_per_req, vocab_begin, local_w
    ) -> tuple[int, SoMaskBuffer]:
        """Allocate from the same sequence as synchronous Verify publications."""
        seq = self._last_seq + 1
        return seq, self.arm_verify_overlap(
            seq, slot_states, qlen_per_req, vocab_begin, local_w
        )

    def arm_verify_overlap(
        self,
        step_seq: int,
        slot_states: Sequence[Any],
        qlen_per_req: Sequence[int],
        vocab_begin: int,
        local_w: int,
    ) -> SoMaskBuffer:
        with self._producer(step_seq):
            return self._arm(step_seq, slot_states, qlen_per_req, vocab_begin, local_w)

    def _fill_tail(self, output, buf, pending, start, width, vocab, *, drafts=None):
        # The producer fence covers this contiguous int32 view through
        # publication. Only touch requests that need a host tail.
        if drafts is None:
            drafts = buf.pinned_draft_in.numpy()
        # Share the expensive grammar work only. Ban lists and gate
        # transitions are request-specific even for the same continuation.
        seen = {}
        masks = output.masks.numpy()
        flags = output.active.numpy()
        forced = output.forced.numpy()
        aligned = start % 32 == width % 32 == 0 and start + width <= vocab
        for preview, key, _, i, offset, n in pending:
            if buf.cancelled.is_set():
                return
            draft = drafts[i]
            truncate = getattr(preview, "_truncate_draft", False)
            prefix = (
                preview.self_loop_prefix_len(draft[: n - 1])
                if getattr(preview, "_loop", None) is not None else 0
            )
            if truncate or prefix == n - 1:
                dst = slice(offset + 1, offset + prefix + 1)
                masks[dst] = masks[offset]
                flags[dst] = flags[offset]
                forced[dst] = forced[offset]
                forced[offset + prefix + 1 : offset + n] = -2 - prefix
                continue
            if forced[offset] >= 0 and forced[offset] != draft[0]:
                continue
            if key is not None:
                key = key, draft[: n - 1].tobytes()
                if key in seen:
                    src = seen[key]
                    sl = slice(offset + 1, offset + n)
                    prev = slice(src + 1, src + n)
                    masks[sl] = masks[prev]
                    flags[sl] = flags[prev]
                    forced[sl] = forced[prev]
                    continue
                seen[key] = offset
            # Single-call GIL-free C++ tail preview for active native SchemaProgram cursors.
            native_preview = (
                getattr(preview._matcher, "preview_tail", None)
                if preview._plan is None
                and preview.is_constrained()
                and preview.trigger_progress == len(preview.trigger_token_ids)
                else None
            )
            if native_preview is not None and n > 1:
                sl = slice(offset + 1, offset + n)
                native_preview(
                    draft,
                    n - 1,
                    start,
                    width,
                    masks[sl],
                    flags[sl],
                    forced[sl],
                )
                continue
            if key is not None:
                # Only the Python traversal mutates its detached snapshot.
                preview = preview.fork(preview=True)
            for k in range(1, n):
                if buf.cancelled.is_set() or not preview.accept_token(draft[k - 1]):
                    break
                mask = preview._next_mask()
                if mask is None:
                    continue
                row = offset + k
                token = preview._anchor[3]
                if aligned:
                    masks[row] = mask.numpy()[0, start // 32 : (start + width) // 32]
                    flags[row] = 1
                    forced[row] = token
                else:
                    _extract(
                        mask,
                        vocab,
                        output,
                        start,
                        width,
                        np.array([row], dtype=np.int32),
                        np.array([[preview._anchor[2]], [token]], dtype=np.int32),
                    )
                    flags[row] = 1
        # Validate after copying, so no request inherits a peer's bans.
        for _, _, policy, i, offset, n in pending:
            banned, gate, initial = policy
            if not banned and gate is None:
                continue
            state = initial
            for row in range(offset + 1, offset + n):
                if gate is not None:
                    state = gate.advance(state, int(drafts[i, row - offset - 1]))
                token = int(forced[row])
                if token >= 0 and (
                    token in banned or (gate is not None and token in gate.bans[state])
                ):
                    forced[row] = -1

    def _arm(self, step_seq, slot_states, qlen_per_req, vocab_begin, local_w):
        if len(qlen_per_req) != len(slot_states) or any(
            not 1 <= n <= 6 for n in qlen_per_req
        ):
            raise ValueError("verify requires an anchor and at most five drafts")
        buf = self._begin(
            step_seq, len(slot_states), sum(qlen_per_req), vocab_begin, local_w
        )
        offsets = []
        offset = 0
        for n in qlen_per_req:
            offsets.append(offset)
            offset += n
        self._anchors(buf, slot_states, offsets, vocab_begin, local_w)
        pending = []
        snapshots = {}
        vocab = 0
        for i, (st, n, offset) in enumerate(zip(slot_states, qlen_per_req, offsets)):
            s = st.grammar_matcher
            if n <= 1 or s is None or s.is_terminated():
                continue
            vocab = s._vocab_size
            # Do not retain the live slot or its mutable generation history.
            gate = st.control_gate_spec
            bans = st.banned_tokens if gate is None else st._static_bans
            policy = bans, gate, st.control_gate_state
            key = s._cursor_key() if len(slot_states) >= 2 else None
            if (getattr(self, "truncate_host_drafts", False)
                    and s.is_host_cursor and s.is_constrained()):
                snapshot = s.detached_cursor()
                snapshot._truncate_draft = True
            elif (
                getattr(s, "_loop", None) is not None and s.is_host_cursor
                and getattr(s._matcher, "preview_tail", None) is not None
            ):
                # Native preview reads an immutable state handle.
                snapshot = s.detached_cursor()
            elif key is None:
                snapshot = s.fork(preview=True)
            else:
                snapshot = snapshots.get(key)
                if snapshot is None:
                    snapshot = snapshots[key] = s.fork(preview=True)
            pending.append((snapshot, key, policy, i, offset, n))

        def watch():
            try:
                if _wait(
                    buf.draft_ready_seq.data_ptr(),
                    step_seq,
                    ctypes.addressof(buf.cancelled.word),
                    self._timeout,
                ):
                    output = GrammarBatch(
                        buf.bitmask_pin,
                        buf.row_mask_pin,
                        torch.empty_like(buf.forced_tokens_pin),
                        buf.forced_tokens_pin,
                    )
                    self._fill_tail(output, buf, pending, vocab_begin, local_w, vocab)
                else:
                    buf.error = CancelledError("grammar publication cancelled")
            except BaseException as exc:
                buf.error = exc
                buf.cancelled.set()
                logger.warning(
                    "keel_grammar_worker_failed error=%s", type(exc).__name__
                )
            finally:
                if buf.cancelled.is_set() and buf.error is None:
                    buf.error = CancelledError("grammar publication cancelled")
                self._store(buf.bitmask_ready_seq.data_ptr(), step_seq, 3)
                worker.set_result(None)

        if pending:
            worker = buf.worker = Future()
            worker.set_running_or_notify_cancel()
            try:
                buf.retired = self._watcher.submit(watch)
            except RuntimeError as exc:
                buf.error = exc
                buf.cancelled.set()
                self._store(buf.bitmask_ready_seq.data_ptr(), step_seq, 3)
                worker.set_result(None)
        else:
            self._store(buf.bitmask_ready_seq.data_ptr(), step_seq, 3)
        return buf

    def close(self) -> None:
        with self._lock:
            self._closed.set()
            for buf in self.slots:
                if buf.worker is not None and not buf.worker.done():
                    buf.cancelled.set()
        on_watcher = threading.current_thread() in self._watch_threads
        self._watcher.shutdown(wait=not on_watcher)
        if on_watcher:
            return
        for buf in self.slots:
            if buf.published is not None:
                buf.published.synchronize()


def _unlink_shm(unlink_fn, name: bytes) -> int:
    """Unlink a POSIX shared-memory name, treating ENOENT as already unlinked."""
    rc = unlink_fn(name)
    if rc != 0 and ctypes.get_errno() == errno.ENOENT:
        return 0
    return rc


@dataclass(frozen=True, slots=True)
class GrammarArenaSpec:
    """Exchange this descriptor through the TP control plane before sampling."""

    name: str
    generation: int
    tp_size: int
    capacity: int
    vocab_size: int


class _DecisionArena:
    @property
    def abort_ptr(self):
        return self._base + 8

    def _check_peer(self, peer, seq, phase, ticket):
        self._check_abort()
        pid = _load(self._base + self._off_decision + peer * 64 + 32)
        if not pid:
            if phase == "vocabulary":
                # Initial rendezvous can overlap a follower's host registration.
                return
            raise RuntimeError("grammar peer never attached")
        # A crashed child can remain a zombie until the coordinator unwinds
        # its Step. A PID existence check alone misses this.
        try:
            state = Path(f"/proc/{pid}/stat").read_bytes().rsplit(b") ", 1)[1]
        except FileNotFoundError:
            raise RuntimeError("grammar peer exited") from None
        if state.startswith((b"Z ", b"X ")):
            raise RuntimeError("grammar peer exited")
        logger.warning(
            "Waiting for TP peer ticket=%s phase=%s seq=%d rank=%d peer=%d",
            ticket, phase, seq, self.rank, peer,
        )

    def _wait_peer(
        self, addr, seq, peer, interval, phase, ticket=None, *, cancel_ptr=None
    ):
        # Rank zero can be inside this wait before the transport starts polling
        # completions. A live PID alone cannot guarantee progress.
        now = time.monotonic()
        deadline = now + TP_STALL_TIMEOUT_S
        probe = min(deadline, now + interval)
        while True:
            remaining = max(0.0, probe - now)
            if cancel_ptr is not None:
                if _load(cancel_ptr):
                    return False
                remaining = min(remaining, 0.0005)
            try:
                if not _wait(addr, seq, self.abort_ptr, remaining):
                    raise RuntimeError("grammar peer aborted")
                return cancel_ptr is None or not _load(cancel_ptr)
            except TimeoutError:
                if interval <= 0:
                    raise
                now = time.monotonic()
                if now < probe:
                    continue
                if now >= deadline:
                    self.abort()
                    raise RuntimeError(
                        f"TP peer stalled phase={phase} seq={seq} peer={peer}"
                    ) from None
                self._check_peer(peer, seq, phase, ticket)
                probe = min(deadline, now + max(1.0, interval))

    def check_decision(self, ticket: int, phase: str, key, *, timeout_s=5.0) -> None:
        self._decide(ticket, phase, key, timeout_s)

    def check_decision_digest(
        self,
        ticket: int,
        phase: str,
        digest: int,
        *,
        local_desc=None,
        timeout_s: float = 5.0,
    ) -> None:
        self._decide_digest(ticket, phase, digest & 0xFFFFFFFFFFFFFFFF, local_desc, timeout_s)

    def agree_binding(self, ticket, ref, signature):
        """Reject this slot on every rank if a lease is missing or Plans differ."""
        vote = 0
        if signature is not None:
            digest = hashlib.blake2b(signature, digest_size=8).digest()
            vote = int.from_bytes(digest, "little") or 1
        return self._decide(ticket, "admission", ref, 5.0, vote)

    def _decide(self, ticket, phase, key, timeout_s, vote=None):
        digest = int.from_bytes(
            hashlib.blake2b(repr((ticket, phase, key)).encode(), digest_size=8).digest(),
            "little",
        )
        return self._decide_digest(ticket, phase, digest, key, timeout_s, vote)

    def _decide_digest(self, ticket, phase, digest, local_desc, timeout_s, vote=None):
        """Check the collective schedule before any rank enters a conditional wait.

        Each follower owns a cache line until the owner releases this round.
        The owner cannot release the next round until every follower has read
        this release and submitted its next vote.
        """
        # Hold the mapping while a native wait releases the GIL during close.
        mapping = self._mapping
        if mapping is None:
            raise RuntimeError("grammar arena closed")
        if self._decision_seq >= (1 << 64) - 1:
            self.abort()
            raise OverflowError("grammar decision sequence exhausted")
        self._decision_seq += 1
        seq = self._decision_seq
        base = self._base + self._off_decision
        accepted = vote != 0
        peer = 0
        native = _native
        try:
            # A peer can abort or invalidate the generation before this rank posts its vote.
            self._check_abort()
            if native is not None and not (base & 7):
                ld = native.keel_atomic_load_acquire_u64
                st = native.keel_atomic_store_release_u64
                if self.rank:
                    addr = base + self.rank * 64
                    st(addr + 8, digest)
                    if vote is not None:
                        st(addr + 16, vote)
                    st(addr, seq)
                    if ld(base) != seq:
                        self._wait_peer(base, seq, 0, timeout_s, phase, ticket)
                    self._check_abort()
                    if vote is not None:
                        accepted = bool(ld(base + 16))
                else:
                    for peer in range(1, self.spec.tp_size):
                        addr = base + peer * 64
                        if ld(addr) != seq:
                            self._wait_peer(addr, seq, peer, timeout_s, phase, ticket)
                        if ld(addr + 8) != digest:
                            raise RuntimeError("divergent speculative schedule")
                        if vote is not None and ld(addr + 16) != vote:
                            accepted = False
                    self._check_abort()
                    if vote is not None:
                        st(base + 16, int(accepted))
                    st(base, seq)
                return accepted

            if self.rank:
                addr = base + self.rank * 64
                _store(addr + 8, digest)
                if vote is not None:
                    _store(addr + 16, vote)
                _store(addr, seq)
                self._wait_peer(base, seq, 0, timeout_s, phase, ticket)
                self._check_abort()
                if vote is not None:
                    accepted = bool(_load(base + 16))
            else:
                for peer in range(1, self.spec.tp_size):
                    addr = base + peer * 64
                    self._wait_peer(addr, seq, peer, timeout_s, phase, ticket)
                    if _load(addr + 8) != digest:
                        raise RuntimeError("divergent speculative schedule")
                    if vote is not None and _load(addr + 16) != vote:
                        accepted = False
                self._check_abort()
                if vote is not None:
                    _store(base + 16, int(accepted))
                _store(base, seq)
            return accepted
        except BaseException as exc:
            self.abort()
            raise RuntimeError(
                f"TP decision failed ticket={ticket} phase={phase} round={seq} "
                f"rank={self.rank} peer={peer} local={local_desc!r}"
            ) from exc


class SharedGrammarArena(_DecisionArena):
    """Single-writer POSIX arena for one in-flight batch on one host.

    Rank zero owns the manager, sessions and token commits. Followers only
    need slot references. All ranks must release after the last consumer
    (including DMA) retires. Use one arena per concurrently live batch.
    A peer failure poisons the generation. Serialize calls within each rank.
    """

    @classmethod
    def create_owner(
        cls,
        tp_size: int,
        capacity: int,
        vocab_size: int,
        *,
        pin_memory: bool = True,
        register=None,
    ):
        """Optionally pass register(address, size) returning an unregister callback
        to register the mapping on the current CUDA device instead of mlock.
        """
        spec = GrammarArenaSpec(
            "/keel-grammar-" + secrets.token_hex(16),
            secrets.randbits(63) + 1,
            tp_size,
            capacity,
            vocab_size,
        )
        return cls(spec, 0, pin_memory, register)

    @classmethod
    def attach_follower(
        cls,
        spec: GrammarArenaSpec,
        rank: int,
        *,
        pin_memory: bool = True,
        register=None,
    ):
        if not 0 < rank < spec.tp_size:
            raise ValueError("invalid grammar follower rank")
        return cls(spec, rank, pin_memory, register)

    def __init__(self, spec, rank, pin, register):
        size, n, vocab = spec.tp_size, spec.capacity, spec.vocab_size
        if (
            not 1 <= size <= 1024
            or not 0 < n < 2**31
            or not 0 < vocab < 2**31
            or vocab % (32 * size)
            or not 0 < spec.generation < 2**64
        ):
            raise ValueError("invalid or unaligned grammar arena geometry")
        self.spec, self.rank = spec, rank
        self._name = spec.name.encode()
        self._unlinked = False
        self._last = 0
        self._aux_seq = 0
        self._aux_lock = threading.Lock()
        self._leased = False
        self._unpin = None
        # A rank owns one ACK for the entire generation. A second reader with
        # the same rank could release a batch while the first is still using it.
        # Mask leases and Aux completions progress independently.
        self._off_aux = (8 + 2 * size) * 8
        self._off_aux_ack = self._off_aux + 5 * 8
        self._decision_seq = 0
        self._off_decision = (self._off_aux_ack + size * 8 + 63) & ~63
        header = self._off_decision + size * 64
        payload = header + n * 16
        masks = (payload + 9 * n + 63) & ~63
        total = masks + n * (vocab // 8)
        libc = ctypes.CDLL(None, use_errno=True)
        libc.shm_open.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_uint)
        libc.shm_unlink.argtypes = (ctypes.c_char_p,)
        self._unlink = libc.shm_unlink
        flags = os.O_RDWR | (0 if rank else os.O_CREAT | os.O_EXCL)
        fd = libc.shm_open(self._name, flags, 0o600)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "grammar shm_open")
        claimed = False
        try:
            if not rank:
                os.posix_fallocate(fd, 0, total)
            if os.fstat(fd).st_size != total:
                raise ValueError("invalid grammar arena size")
            self._mapping = mmap.mmap(fd, total, flags=mmap.MAP_SHARED)
            self._base = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
            if rank and (
                _load(self._base) != spec.generation
                or [_load(self._base + 8 * i) for i in (4, 5, 6)] != [size, n, vocab]
            ):
                raise ValueError("stale grammar arena generation or geometry")
            if rank:
                if _load(self._base + 8):
                    raise RuntimeError("grammar arena aborted")
                claimed = _claim(self._base + 64 + 8 * (size + rank), 1)
                if not claimed:
                    raise ValueError("grammar rank already attached")
            if register is not None:
                self._unpin = register(self._base, total)
                if not callable(self._unpin):
                    raise TypeError("register must return an unregister callback")
            elif pin:
                ptr, length = ctypes.c_void_p(self._base), ctypes.c_size_t(total)
                if libc.mlock(ptr, length):
                    logger.warning(
                        "grammar mlock failed, using pageable memory: %s",
                        os.strerror(ctypes.get_errno()),
                    )
                else:
                    self._unpin = lambda: libc.munlock(ptr, length)

            def view(offset, dtype, shape):
                # NumPy retains the mapping while any returned tensor lives.
                return torch.from_numpy(
                    np.frombuffer(
                        self._mapping,
                        dtype=dtype,
                        count=int(np.prod(shape)),
                        offset=offset,
                    ).reshape(shape)
                )

            _store(self._base + self._off_decision + rank * 64 + 32, os.getpid())
            self._refs = view(header, np.uint64, (n, 2))
            self._counts = view(payload, np.int32, (n,))
            self._forced = view(payload + 4 * n, np.int32, (n,))
            self._active = view(payload + 8 * n, np.uint8, (n,))
            self._masks = view(masks, np.int32, (size, n, vocab // (32 * size)))
            if not rank:
                for i, value in enumerate((size, n, vocab), 4):
                    _store(self._base + i * 8, value)
                _store(self._base, spec.generation)
                self._cleanup = weakref.finalize(
                    self, _unlink_shm, self._unlink, self._name
                )
                if size == 1:
                    self.unlink()
        except BaseException:
            if claimed:
                self.abort()
            if not rank:
                _unlink_shm(self._unlink, self._name)
            if callable(self._unpin):
                self._unpin()
            self._refs = self._counts = self._forced = None
            self._active = self._masks = self._mapping = None
            raise
        finally:
            os.close(fd)

    def all_followers_attached(self) -> bool:
        """Return True once every follower rank has claimed its attachment slot."""
        if self._mapping is None:
            return False
        size = self.spec.tp_size
        return all(_load(self._base + 64 + 8 * (size + r)) != 0 for r in range(1, size))

    def unlink(self) -> None:
        """Remove the /dev/shm name while keeping live mappings valid until close."""
        if self.rank or self._unlinked:
            return
        self._unlinked = True
        cleanup = getattr(self, "_cleanup", None)
        if cleanup is not None and cleanup():
            raise OSError(ctypes.get_errno(), "grammar shm_unlink")

    def unlink_if_all_attached(self) -> bool:
        """Unlink the /dev/shm name once all followers have attached so SIGKILL cannot leak it."""
        if self.rank or self._unlinked or not self.all_followers_attached():
            return False
        self.unlink()
        return True

    def _begin(self, seq):
        if self._mapping is None or self._leased or not self._last < seq < 2**64:
            raise ValueError("closed arena, unreleased lease or stale sequence")
        if _load(self._base) != self.spec.generation:
            self.abort()
            raise ValueError("stale grammar arena generation")
        self._check_abort()

    def _check_abort(self):
        failure = _load(self._base + 8)
        if failure:
            raise RuntimeError(f"grammar arena aborted by rank {failure - 1}")

    def _lease(self, seq, n):
        self._check_abort()
        self._last, self._leased = seq, True
        return GrammarBatch(
            self._masks[self.rank, :n],
            self._active[:n],
            self._counts[:n],
            self._forced[:n],
        )

    def publish(
        self, seq: int, states: Sequence[Any], *, timeout_s: float = 30
    ) -> GrammarBatch:
        """Fill one owner batch from committed slots and publish all TP slices."""
        if self.rank:
            raise PermissionError("only the grammar owner can publish")
        self._begin(seq)
        self.unlink_if_all_attached()
        try:
            n = len(states)
            if (
                not 0 < n <= self.spec.capacity
                or len({st.slot for st in states}) != n
                or any(
                    st.ref is None
                    or st.ref.slot != st.slot
                    or not 0 <= st.slot < 2**32
                    or not 0 <= st.ref.generation < 2**32
                    for st in states
                )
            ):
                raise ValueError("invalid grammar slots")
            # Prepare private masks while stragglers still own the shared lease.
            deadline = time.monotonic() + timeout_s
            pending = []
            if self._last:
                for rank in range(1, self.spec.tp_size):
                    ack = self._base + 64 + 8 * rank
                    if _load(ack) != self._last:
                        pending.append(ack)
            out = GrammarSession.fill_batch(
                [st.grammar_matcher for st in states],
                vocab_size=self.spec.vocab_size,
                active=None if pending else self._active[:n],
                forced=None if pending else self._forced[:n],
                popcount=None if pending else self._counts[:n],
            )
            forced = out.forced.numpy()
            for i in np.flatnonzero(forced >= 0):
                if not states[i].allows_grammar_hint(int(forced[i])):
                    forced[i] = -1
            if pending:
                for ack in pending:
                    remaining = deadline - time.monotonic()
                    if not _wait(ack, self._last, self._base + 8, remaining):
                        raise RuntimeError("grammar follower aborted")
                self._active[:n].copy_(out.active)
                self._forced[:n].copy_(out.forced)
                self._counts[:n].copy_(out.popcount)
            self._refs.numpy()[:n] = [(st.slot, st.ref.generation) for st in states]
            self._masks.numpy()[:, :n] = (
                out.masks.numpy().reshape(n, self.spec.tp_size, -1).transpose(1, 0, 2)
            )
            if _load(self._base + 8):
                raise RuntimeError("grammar follower aborted")
            _store(self._base + 24, n)
            _store(self._base + 16, seq)
            return self._lease(seq, n)
        except BaseException:
            self.abort()
            raise

    def wait(
        self, seq: int, refs: Sequence[Any], *, timeout_s: float = 30
    ) -> GrammarBatch:
        """Acquire zero-copy views after validating the complete ordered slot list."""
        if not self.rank:
            raise ValueError("owner must publish")
        self._begin(seq)
        try:
            if not _wait(self._base + 16, seq, self._base + 8, timeout_s):
                raise RuntimeError("grammar owner aborted or closed")
            n = len(refs)
            if (
                n != _load(self._base + 24)
                or n > self.spec.capacity
                or self._refs[:n].tolist()
                != [[ref.slot, ref.generation] for ref in refs]
            ):
                raise ValueError("stale grammar slot generation or order")
            return self._lease(seq, n)
        except BaseException:
            self.abort()
            raise

    def release(self, seq: int):
        if self._mapping is None or not self._leased or seq != self._last:
            raise ValueError("no matching grammar lease")
        _store(self._base + 64 + 8 * self.rank, seq)
        self._leased = False

    def publish_aux_result(
        self, ticket: int, status: int, fault_code: int, flags: int,
        *, timeout_s: float = 30.0,
    ) -> None:
        """Broadcast one rank-0 constraint aux result to all TP followers."""
        if self.rank:
            raise PermissionError("only the grammar owner can publish aux results")
        with self._aux_lock:
            try:
                seq = self._next_aux_seq()
                self.unlink_if_all_attached()
                if self._aux_seq:
                    deadline = time.monotonic() + timeout_s
                    for rank in range(1, self.spec.tp_size):
                        if not _wait(
                            self._base + self._off_aux_ack + rank * 8,
                            self._aux_seq,
                            self._base + 8,
                            deadline - time.monotonic(),
                        ):
                            raise RuntimeError("grammar follower aborted")
                off = self._base + self._off_aux
                _store(off + 8, int(ticket))
                _store(off + 16, int(status))
                _store(off + 24, int(fault_code))
                _store(off + 32, int(flags))
                _store(off, seq)
                self._aux_seq = seq
            except BaseException:
                self.abort()
                raise

    def _next_aux_seq(self) -> int:
        if self._mapping is None:
            raise ValueError("closed grammar arena")
        self._check_abort()
        if _load(self._base) != self.spec.generation or self._aux_seq == 2**64 - 1:
            raise ValueError("stale or exhausted grammar aux generation")
        return self._aux_seq + 1

    def wait_aux_result(
        self, ticket: int, *, timeout_s: float = 30.0
    ) -> tuple[int, int, int]:
        """Wait for rank-0's published constraint aux result for ``ticket``."""
        if not self.rank:
            raise ValueError("owner must publish aux results")
        with self._aux_lock:
            try:
                seq = self._next_aux_seq()
                off = self._base + self._off_aux
                if not _wait(off, seq, self._base + 8, timeout_s):
                    raise RuntimeError("grammar owner aborted or closed")
                seen_ticket = _load(off + 8)
                if seen_ticket != int(ticket):
                    raise ValueError(
                        f"grammar aux ticket mismatch: expected {ticket}, got {seen_ticket}"
                    )
                result = (_load(off + 16), _load(off + 24), _load(off + 32))
                _store(self._base + self._off_aux_ack + self.rank * 8, seq)
                self._aux_seq = seq
                return result
            except BaseException:
                self.abort()
                raise

    def abort(self):
        if self._mapping is not None:
            _claim(self._base + 8, self.rank + 1)

    def close(self):
        if self._mapping is None:
            return
        self.abort()
        try:
            if not self.rank:
                self.unlink()
        finally:
            try:
                if self._unpin is not None:
                    self._unpin()
            finally:
                with self._aux_lock:
                    self._refs = self._counts = self._forced = None
                    self._active = self._masks = None
                    self._mapping = None


def cuda_host_register_shm(address: int, size: int):
    """Pin an existing POSIX shared-memory mapping into CUDA host memory."""
    from cuda.bindings import runtime as cudart

    err = cudart.cudaHostRegister(
        int(address),
        int(size),
        cudart.cudaHostRegisterPortable | cudart.cudaHostRegisterMapped,
    )
    rc = err[0] if isinstance(err, tuple) else err
    if int(rc) != 0:
        raise RuntimeError(f"cudaHostRegister failed with error {int(rc)}")

    def unregister() -> None:
        cudart.cudaHostUnregister(int(address))

    return unregister


@dataclass(frozen=True, slots=True)
class VerifyGrammarArenaSpec:
    """Exchange this descriptor across TP ranks to share Verify host previews."""

    name: str
    generation: int
    tp_size: int
    max_reqs: int
    max_rows: int
    vocab_size: int


class _PlanView(ctypes.Structure):
    """Borrow the Plan tables and vocabulary from a live GrammarSession."""

    _fields_ = [
        ("tables", ctypes.c_void_p * 20),
        ("states", ctypes.c_int32),
        ("guards", ctypes.c_int32),
        ("edits", ctypes.c_int32),
        ("eos", ctypes.c_int32),
        ("max_opens", ctypes.c_int32),
    ]

    def __init__(self, session):
        p, v = session._plan, session._vocab
        bm = p.bitmap
        arrays = (
            p.masks, p.mask_ids, p.offsets, p.tokens, p.targets, p.defaults,
            p.effects, p.contexts, p.forced, v.open_counts,
        )
        if bm is not None:
            arrays += (
                bm.guards_m0, bm.guards_m1, bm.guards_a0, bm.effects_clr,
                bm.effects_set, bm.edge_guards, bm.g_offsets, bm.g_words,
                bm.g_bits, bm.g_guards,
            )
        super().__init__()
        for i, arr in enumerate(arrays):
            if arr is not None:
                self.tables[i] = arr.ctypes.data
        self.states = len(p.mask_ids)
        self.guards = len(bm.guards_m0) if bm else 0
        self.edits = len(bm.effects_set) if bm else 0
        self.eos = v.eos_id
        self.max_opens = v.max_opens if p.uses_depth_stack else 0


class SharedVerifyGrammarArena(_DecisionArena):
    """Single-writer four-slot POSIX arena for TP-shared Verify previews.

    Rank 0 executes anchor and speculative tail previews once over the full
    vocabulary and scatters per-rank bitmask shards into contiguous
    ``[tp_size, RING_SLOTS * max_rows, shard_words]`` shared storage. Followers attach
    zero-copy views directly into ``VerifyMaskRing`` and wait on atomic
    sequence words without running any host grammar traversal.
    """

    @classmethod
    def create_owner(
        cls,
        tp_size: int,
        max_reqs: int,
        max_rows: int,
        vocab_size: int,
        *,
        pin_memory: bool = True,
        register=None,
    ) -> SharedVerifyGrammarArena:
        spec = VerifyGrammarArenaSpec(
            "/keel-vgrammar-" + secrets.token_hex(16),
            secrets.randbits(63) + 1,
            tp_size,
            max_reqs,
            max_rows,
            vocab_size,
        )
        return cls(spec, 0, pin_memory, register)

    @classmethod
    def attach_follower(
        cls,
        spec: VerifyGrammarArenaSpec,
        rank: int,
        *,
        pin_memory: bool = True,
        register=None,
    ) -> SharedVerifyGrammarArena:
        if not 0 < rank < spec.tp_size:
            raise ValueError("invalid verify grammar follower rank")
        return cls(spec, rank, pin_memory, register)

    def __init__(self, spec: VerifyGrammarArenaSpec, rank: int, pin: bool, register):
        tp, reqs, rows, vocab = (
            spec.tp_size,
            spec.max_reqs,
            spec.max_rows,
            spec.vocab_size,
        )
        if (
            not 1 <= tp <= 1024
            or not 0 < reqs < 2**31
            or not 0 < rows < 2**31
            or not 0 < vocab < 2**31
            or vocab % (32 * tp)
            or not 0 < spec.generation < 2**64
        ):
            raise ValueError("invalid or unaligned verify grammar arena geometry")
        self.spec = spec
        self.rank = rank
        self.shard_words = vocab // (32 * tp)
        self._name = spec.name.encode()
        self._unlinked = False
        self._unpin = None
        self._slot_last_seq = [0] * RING_SLOTS
        self._plan_views = weakref.WeakKeyDictionary()

        # Six global u64s, four per-slot tables, rank attachment and slot ACKs.
        self._off_anchor = 6 * 8
        self._off_tail = self._off_anchor + RING_SLOTS * 8
        self._off_nreqs = self._off_tail + RING_SLOTS * 8
        self._off_nrows = self._off_nreqs + RING_SLOTS * 8
        self._off_attached = self._off_nrows + RING_SLOTS * 8
        self._off_ack = self._off_attached + tp * 8
        self._off_validation = (self._off_ack + RING_SLOTS * tp * 8 + 63) & ~63
        self._off_tail_error = self._off_validation + RING_SLOTS * 16
        self._off_decision = self._off_tail_error + 64
        self._decision_seq = 0
        header = self._off_decision + tp * 64
        self._validated_seq = 0
        source_off = header + RING_SLOTS * reqs * 4 * 8
        total_rows = RING_SLOTS * rows
        prefix_off = source_off + total_rows * 4
        active_off = (prefix_off + total_rows + 63) & ~63
        forced_off = (active_off + total_rows + 63) & ~63
        masks_off = (forced_off + total_rows * 4 + 63) & ~63
        total = masks_off + tp * total_rows * self.shard_words * 4

        libc = ctypes.CDLL(None, use_errno=True)
        libc.shm_open.argtypes = (ctypes.c_char_p, ctypes.c_int, ctypes.c_uint)
        libc.shm_unlink.argtypes = (ctypes.c_char_p,)
        self._unlink = libc.shm_unlink
        flags = os.O_RDWR | (0 if rank else os.O_CREAT | os.O_EXCL)
        fd = libc.shm_open(self._name, flags, 0o600)
        if fd < 0:
            raise OSError(ctypes.get_errno(), "verify grammar shm_open")
        claimed = False
        try:
            if not rank:
                os.posix_fallocate(fd, 0, total)
            if os.fstat(fd).st_size != total:
                raise ValueError("invalid verify grammar arena size")
            self._mapping = mmap.mmap(fd, total, flags=mmap.MAP_SHARED)
            self._base = ctypes.addressof(ctypes.c_char.from_buffer(self._mapping))
            if rank and (
                _load(self._base) != spec.generation
                or [_load(self._base + 8 * i) for i in (2, 3, 4, 5)]
                != [tp, reqs, rows, vocab]
            ):
                raise ValueError("stale verify grammar arena generation or geometry")
            if rank:
                if _load(self._base + 8):
                    raise RuntimeError("verify grammar arena aborted")
                claimed = _claim(self._base + self._off_attached + 8 * rank, 1)
                if not claimed:
                    raise ValueError("verify grammar rank already attached")
            if register is not None:
                self._unpin = register(self._base, total)
                if not callable(self._unpin):
                    raise TypeError("register must return an unregister callback")
            elif pin:
                ptr, length = ctypes.c_void_p(self._base), ctypes.c_size_t(total)
                if libc.mlock(ptr, length):
                    logger.warning(
                        "verify grammar mlock failed, using pageable memory: %s",
                        os.strerror(ctypes.get_errno()),
                    )
                else:
                    self._unpin = lambda: libc.munlock(ptr, length)

            def view(offset, dtype, shape):
                return torch.from_numpy(
                    np.frombuffer(
                        self._mapping,
                        dtype=dtype,
                        count=int(np.prod(shape)),
                        offset=offset,
                    ).reshape(shape)
                )

            _store(self._base + self._off_decision + rank * 64 + 32, os.getpid())
            self._meta = view(header, np.uint64, (RING_SLOTS, reqs, 4))
            self._source_rows = view(source_off, np.int32, (RING_SLOTS, rows)).numpy()
            self.prefixes = view(prefix_off, np.uint8, (RING_SLOTS, rows)).numpy()
            self._expected_meta = np.empty((reqs, 4), dtype=np.uint64)
            self._active = view(active_off, np.uint8, (total_rows,))
            self._forced = view(forced_off, np.int32, (total_rows,))
            self._all_masks = view(
                masks_off, np.int32, (tp, total_rows, self.shard_words)
            )
            if not rank:
                self._active.zero_()
                self._forced.fill_(-1)
                self._all_masks.fill_(-1)
                for i, value in enumerate((tp, reqs, rows, vocab), 2):
                    _store(self._base + i * 8, value)
                _store(self._base, spec.generation)
                self._cleanup = weakref.finalize(
                    self, _unlink_shm, self._unlink, self._name
                )
                if tp == 1:
                    self.unlink()
        except BaseException:
            if claimed:
                self.abort()
            if not rank:
                _unlink_shm(self._unlink, self._name)
            if callable(self._unpin):
                self._unpin()
            self._meta = self._active = self._forced = None
            self._source_rows = self.prefixes = None
            self._all_masks = self._mapping = None
            raise
        finally:
            os.close(fd)

    def all_followers_attached(self) -> bool:
        """Return True once every follower rank has claimed its attachment slot."""
        if self._mapping is None:
            return False
        return all(
            _load(self._base + self._off_attached + 8 * r) != 0
            for r in range(1, self.spec.tp_size)
        )

    def unlink(self) -> None:
        """Remove the /dev/shm name while keeping live mappings valid until close."""
        if self.rank or self._unlinked:
            return
        self._unlinked = True
        cleanup = getattr(self, "_cleanup", None)
        if cleanup is not None and cleanup():
            raise OSError(ctypes.get_errno(), "verify grammar shm_unlink")

    def unlink_if_all_attached(self) -> bool:
        """Unlink the /dev/shm name once all followers have attached so SIGKILL cannot leak it."""
        if self.rank or self._unlinked or not self.all_followers_attached():
            return False
        self.unlink()
        return True

    def rank_views(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-copy ``(source_masks, source_active, source_forced)`` for this rank."""
        if self._mapping is None:
            raise ValueError("verify grammar arena closed")
        self.unlink_if_all_attached()
        return self._all_masks[self.rank], self._active, self._forced

    def _check_abort(self) -> None:
        if self._mapping is None:
            raise RuntimeError("verify grammar arena closed")
        if _load(self._base) != self.spec.generation:
            self.abort()
            raise ValueError("stale verify grammar arena generation")
        failure = _load(self._base + 8)
        if failure:
            raise RuntimeError(f"verify grammar arena aborted by rank {failure - 1}")

    def wait_slot_free(self, step_seq: int, *, timeout_s: float = 30.0) -> None:
        """Owner waits for all followers to acknowledge the previous cycle on this slot."""
        if self.rank:
            raise PermissionError("only owner waits for slot reuse")
        self._check_abort()
        if not max(self._slot_last_seq) < step_seq < 1 << 64:
            raise ValueError("stale verify grammar sequence")
        slot_idx = step_seq & RING_MASK
        prev = self._slot_last_seq[slot_idx]
        if prev == 0:
            return
        tp = self.spec.tp_size
        base_ack = self._base + self._off_ack + slot_idx * tp * 8
        for r in range(1, tp):
            if _load(base_ack + r * 8) == prev:
                continue
            self._wait_peer(base_ack + r * 8, prev, r, timeout_s, "verify_ack")
        self._check_abort()

    def write_slot_meta(
        self, step_seq: int, slot_states: Sequence[Any], qlen_per_req: Sequence[int]
    ) -> None:
        slot_idx = step_seq & RING_MASK
        n = len(slot_states)
        total_rows = sum(qlen_per_req)
        if n > self.spec.max_reqs or total_rows > self.spec.max_rows:
            raise ValueError("verify grammar batch exceeds arena capacity")
        meta = self._meta.numpy()[slot_idx, :n]
        for i, (st, w) in enumerate(zip(slot_states, qlen_per_req, strict=True)):
            gen = st.ref.generation if st.ref is not None else 0
            meta[i, 0] = st.slot
            meta[i, 1] = gen
            meta[i, 2] = st.position
            meta[i, 3] = w
        _store(self._base + self._off_nreqs + slot_idx * 8, n)
        _store(self._base + self._off_nrows + slot_idx * 8, total_rows)

    def _mask_ptr(self, slot_idx, row=0):
        if not 0 <= slot_idx < RING_SLOTS or not 0 <= row < self.spec.max_rows:
            raise ValueError("invalid shared mask position")
        offset = slot_idx * self.spec.max_rows + row
        return self._all_masks.data_ptr() + offset * self.shard_words * 4

    _NATIVE_PLAN_PREVIEW_MAX_TOKENS = 7

    def preview_plan(self, session, draft, slot, first, flags, forced):
        n = len(draft)
        if (
            _native_preview is None
            or session._stack.bit_length() > 512
            or n > self._NATIVE_PLAN_PREVIEW_MAX_TOKENS
        ):
            return False
        if (
            session._vocab_size != self.spec.vocab_size
            or session._plan.masks.shape[1] != self.spec.tp_size * self.shard_words
            or first + n > self.spec.max_rows
            or any(
                a.shape != (n,) or a.dtype != dtype or not a.flags.c_contiguous
                for a, dtype in (
                    (draft, np.int32), (flags, np.uint8), (forced, np.int32)
                )
            )
        ):
            raise ValueError("invalid shared Plan preview geometry")
        # The same Plan can be bound to distinct Vocab instances.
        views = self._plan_views.get(session._plan)
        if views is None:
            views = self._plan_views.setdefault(
                session._plan, weakref.WeakKeyDictionary()
            )
        view = views.get(session._vocab)
        if view is None:
            views[session._vocab] = view = _PlanView(session)
        stack = (ctypes.c_uint64 * 8).from_buffer_copy(
            session._stack.to_bytes(64, "little")
        )
        if _native_preview(
            ctypes.byref(view), session._state, stack, draft.ctypes.data, n,
            self._mask_ptr(slot, first), flags.ctypes.data, forced.ctypes.data,
            self.spec.tp_size, self._all_masks.stride(0), self.shard_words,
        ):
            raise RuntimeError("native Plan preview failed")
        return True

    def scatter_full_rows(
        self, slot_idx: int, rows: Sequence[int], full_masks: np.ndarray,
    ) -> None:
        tp = self.spec.tp_size
        if full_masks.shape != (len(rows), tp * self.shard_words):
            raise ValueError("invalid TP shard geometry")
        if _native_tp is not None:
            src = np.ascontiguousarray(full_masks, dtype=np.int32)
            indices = np.ascontiguousarray(rows, dtype=np.int32)
            if indices.ndim != 1 or _native_tp(
                self._mask_ptr(slot_idx), src.ctypes.data, indices.ctypes.data, None,
                len(rows), self.spec.max_rows, tp, self._all_masks.stride(0),
                self.shard_words,
            ):
                raise ValueError("invalid TP shard rows")
        else:
            for row, mask in zip(rows, full_masks, strict=True):
                self.scatter_full_row(slot_idx, row, mask)

    def clear_active_rows(self, slot_idx: int) -> None:
        """Neutralize retired shards after both the follower ACKs and local DMA."""
        base = slot_idx * self.spec.max_rows
        if _native_tp is not None:
            if _native_tp(
                self._mask_ptr(slot_idx), None, None, self._active.data_ptr() + base,
                self.spec.max_rows, self.spec.max_rows, self.spec.tp_size,
                self._all_masks.stride(0), self.shard_words,
            ):
                raise RuntimeError("failed to clear retired masks")
        else:
            flags = self._active.numpy()[base : base + self.spec.max_rows]
            for row in np.flatnonzero(flags):
                self._all_masks.numpy()[:, base + row, :] = -1

    def scatter_full_row(self, slot_idx: int, row: int, full_mask: np.ndarray) -> None:
        base = slot_idx * self.spec.max_rows
        self._all_masks.numpy()[:, base + row, :] = full_mask.reshape(
            self.spec.tp_size, self.shard_words
        )

    def publish_anchors(self, step_seq: int) -> None:
        if self.rank:
            raise PermissionError("only owner publishes anchors")
        self._check_abort()
        if not max(self._slot_last_seq) < step_seq < 1 << 64:
            raise ValueError("stale verify grammar anchor")
        self.unlink_if_all_attached()
        slot_idx = step_seq & RING_MASK
        self._slot_last_seq[slot_idx] = step_seq
        _store(self._base + self._off_anchor + slot_idx * 8, step_seq)

    def publish_tail(
        self, step_seq: int, *, failed: bool = False, preserve_anchors: bool = False
    ) -> None:
        if self.rank:
            raise PermissionError("only owner publishes tail")
        self._check_abort()
        slot_idx = step_seq & RING_MASK
        if not step_seq or self._slot_last_seq[slot_idx] != step_seq:
            raise ValueError("stale verify grammar tail")
        if failed and not preserve_anchors:
            # Every rank must still enter the same graph. Neutralize partial
            # output before releasing the fence and fail the whole receipt.
            start = slot_idx * self.spec.max_rows
            rows = slice(start, start + self.spec.max_rows)
            self._all_masks.numpy()[:, rows, :] = -1
            self._active.numpy()[rows] = 0
            self._forced.numpy()[rows] = -1
        if failed:
            _store(self._base + self._off_tail_error + slot_idx * 8, step_seq)
        _store(self._base + self._off_tail + slot_idx * 8, step_seq)

    def tail_failed(self, step_seq: int) -> bool:
        """Check after acquiring the tail while the slot lease is still held."""
        offset = self._off_tail_error + (step_seq & RING_MASK) * 8
        return _load(self._base + offset) == step_seq

    def wait_anchors(
        self,
        step_seq: int,
        slot_states: Sequence[Any],
        qlen_per_req: Sequence[int],
        *,
        timeout_s: float = 30.0,
    ) -> None:
        if not self.rank:
            raise ValueError("owner publishes anchors")
        self._check_abort()
        if not max(self._slot_last_seq) < step_seq < 1 << 64:
            raise ValueError("stale verify grammar anchor")
        slot_idx = step_seq & RING_MASK
        n = len(slot_states)
        total_rows = sum(qlen_per_req)
        if n > self.spec.max_reqs or total_rows > self.spec.max_rows:
            raise ValueError("verify grammar batch exceeds arena capacity")
        expected = self._expected_meta[:n]
        for i, (st, w) in enumerate(zip(slot_states, qlen_per_req, strict=True)):
            expected[i, 0] = st.slot
            expected[i, 1] = st.ref.generation if st.ref is not None else 0
            expected[i, 2] = st.position
            expected[i, 3] = int(w)
        self._wait_peer(
            self._base + self._off_anchor + slot_idx * 8,
            step_seq, 0, timeout_s, "verify_anchors",
        )
        owner_n = _load(self._base + self._off_nreqs + slot_idx * 8)
        owner_rows = _load(self._base + self._off_nrows + slot_idx * 8)
        if n != owner_n or total_rows != owner_rows:
            logger.error(
                "verify grammar batch geometry mismatch rank=%d step_seq=%d "
                "local=(%d,%d) owner=(%d,%d)",
                self.rank,
                step_seq,
                n,
                total_rows,
                owner_n,
                owner_rows,
            )
            self.abort()
            raise ValueError("verify grammar batch geometry mismatch")
        actual = self._meta.numpy()[slot_idx, :n]
        if not np.array_equal(actual, expected):
            logger.error(
                "verify grammar slot metadata mismatch rank=%d step_seq=%d "
                "local=%s owner=%s",
                self.rank,
                step_seq,
                expected.tolist(),
                actual.tolist(),
            )
            self.abort()
            raise ValueError("verify grammar slot metadata mismatch")
        self._slot_last_seq[slot_idx] = step_seq

    def validate_cursors(
        self,
        step_seq: int,
        valid: bool,
        *,
        timeout_s: float,
        draft: bool = True,
        suffix: bool = False,
        mapping: np.ndarray | None = None,
    ) -> bool:
        """Agree on fallback or the exact set of sources before consuming a Draft."""
        self._check_abort()
        slot = step_seq & RING_MASK
        addr = self._base + self._off_validation + slot * 16
        if (
            step_seq <= self._validated_seq
            or step_seq != max(self._slot_last_seq)
        ):
            raise ValueError("stale verify grammar validation")
        rows = len(mapping) if mapping is not None else 0
        sources = (int(draft) | (int(suffix) << 1) | (rows << 2)) if valid else 0
        if not self.rank:
            if sources and rows:
                self._source_rows[slot, :rows] = mapping
            _store(addr + 8, sources)
            _store(addr, step_seq)
        else:
            try:
                if _load(addr) != step_seq:
                    self._wait_peer(addr, step_seq, 0, timeout_s, "verify_cursors")
                accepted = _load(addr + 8)
                self._check_abort()
                if _load(addr) != step_seq or (accepted and accepted != sources):
                    raise RuntimeError("inconsistent verify grammar validation")
                if accepted and rows and not np.array_equal(
                    self._source_rows[slot, :rows], mapping
                ):
                    raise RuntimeError("inconsistent verify grammar row mapping")
                valid = bool(accepted)
            except BaseException:
                self.abort()
                raise
        self._validated_seq = step_seq
        return valid

    def tail_ready(self, step_seq: int) -> bool:
        """Acquire the exact owner publication before bypassing the watcher."""
        self._check_abort()
        slot = step_seq & RING_MASK
        if not step_seq or self._slot_last_seq[slot] != step_seq:
            raise ValueError("stale verify grammar tail")
        value = _load(self._base + self._off_tail + slot * 8)
        self._check_abort()
        return value == step_seq

    def wait_tail(
        self, step_seq: int, cancel_ptr: int, *, timeout_s: float = 30.0
    ) -> bool:
        if not self.rank:
            raise ValueError("owner publishes tail")
        slot_idx = step_seq & RING_MASK
        self._check_abort()
        if not step_seq or self._slot_last_seq[slot_idx] != step_seq:
            raise ValueError("stale verify grammar tail")
        return self._wait_peer(
            self._base + self._off_tail + slot_idx * 8,
            step_seq, 0, timeout_s, "verify_tail", cancel_ptr=cancel_ptr,
        )

    def ack_slot(self, step_seq: int) -> None:
        if self._mapping is None or step_seq <= 0:
            return
        slot_idx = step_seq & RING_MASK
        # Late callbacks must never regress a newer lease's acknowledgement.
        if _load(self._base + self._off_anchor + slot_idx * 8) != step_seq:
            return
        tp = self.spec.tp_size
        _store(
            self._base + self._off_ack + (slot_idx * tp + self.rank) * 8,
            step_seq,
        )

    def abort(self, *, from_close: bool = False) -> None:
        if self._mapping is not None:
            if _claim(self._base + 8, self.rank + 1) and not from_close:
                logger.error(
                    "SharedVerifyGrammarArena aborted by rank=%d",
                    self.rank,
                    stack_info=True,
                )

    def close(self) -> None:
        if self._mapping is None:
            return
        self.abort(from_close=True)
        try:
            if not self.rank:
                self.unlink()
        finally:
            try:
                if self._unpin is not None:
                    self._unpin()
            finally:
                self._meta = self._active = self._forced = None
                self._source_rows = self.prefixes = None
                self._all_masks = self._mapping = None
