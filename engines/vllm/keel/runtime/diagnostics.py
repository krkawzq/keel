# SPDX-License-Identifier: Apache-2.0
"""Safe structured diagnostics for engine step and CUDA Graph failures."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, TextIO

import torch

_LAST_MEM_SAMPLE: dict[
    int, tuple[float, int | None, int | None, int | None, int | None]
] = {}

_ALLOWED_CUDA_GRAPH_APIS = frozenset(
    {
        "cudaStreamBeginCapture",
        "cudaStreamEndCapture",
        "cudaStreamIsCapturing",
        "cudaGraphInstantiate",
        "cudaGraphUpload",
        "cudaGraphLaunch",
        "cudaGraphExecDestroy",
        "cudaGraphDestroy",
    }
)

_SAFE_CONTEXT_KEYS = frozenset(
    {
        "rank",
        "tp_size",
        "ticket",
        "active_ticket",
        "mode",
        "bucket_rows",
        "graph_family",
        "cuda_api",
        "cuda_code",
        "was_offloaded",
        "exec_resident",
        "free_bytes",
        "total_bytes",
        "torch_allocated_bytes",
        "torch_reserved_bytes",
        "vmm_tag_stats",
        "captured_graphs",
        "instantiated_graphs",
        "device",
    }
)


def extract_safe_frames(exc: BaseException | None) -> list[list[Any]]:
    """Return ``[filename, lineno, funcname]`` frames without locals or source."""
    if exc is None:
        return []
    frames: list[list[Any]] = []
    tb = exc.__traceback__
    for frame, lineno in traceback.walk_tb(tb):
        code = frame.f_code
        frames.append([Path(code.co_filename).name, int(lineno), str(code.co_name)])
    return frames


def find_cuda_graph_error(exc: BaseException | None) -> tuple[str | None, int | None]:
    """Walk the exception chain for a verified ``CudaGraphError`` ``(api, code)``."""
    from .vmm_offload import CudaGraphError

    seen: set[int] = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, CudaGraphError):
            api = cur.api
            code = cur.code
            if (
                isinstance(api, str)
                and api in _ALLOWED_CUDA_GRAPH_APIS
                and isinstance(code, int)
                and not isinstance(code, bool)
            ):
                return api, int(code)
        cur = cur.__cause__ if cur.__cause__ is not None else cur.__context__
    return None, None


def safe_cleanup_error_record(exc: BaseException, stage: str) -> dict[str, Any]:
    """Build a request-free summary for a secondary cleanup failure."""
    api, code = find_cuda_graph_error(exc)
    rec: dict[str, Any] = {
        "stage": str(stage),
        "type": type(exc).__name__,
    }
    if api is not None:
        rec["cuda_api"] = api
    if code is not None:
        rec["cuda_code"] = code
    return rec


def attach_cleanup_error(
    primary: BaseException, cleanup_exc: BaseException, stage: str
) -> dict[str, Any]:
    """Record a secondary cleanup failure on ``primary`` without masking it."""
    try:
        rec = safe_cleanup_error_record(cleanup_exc, stage)
        existing = getattr(primary, "_keel_cleanup_errors", None)
        if not isinstance(existing, list):
            existing = []
            primary._keel_cleanup_errors = existing  # type: ignore[attr-defined]
        if len(existing) < 16:
            existing.append(rec)
        return rec
    except BaseException:
        return {}


def attach_graph_diag_context(exc: BaseException, ctx: dict[str, Any]) -> None:
    """Attach whitelisted graph diagnostic fields to an exception safely."""
    try:
        existing = getattr(exc, "_keel_diag_context", None)
        merged: dict[str, Any] = dict(existing) if isinstance(existing, dict) else {}
        for k, v in ctx.items():
            if k in _SAFE_CONTEXT_KEYS and (k not in merged or merged[k] is None):
                merged[k] = v
        exc._keel_diag_context = merged  # type: ignore[attr-defined]
    except BaseException:
        pass


def _sanitize_tag_stats(raw: Any) -> dict[str, dict[str, int]] | None:
    if not isinstance(raw, dict):
        return None
    out: dict[str, dict[str, int]] = {}
    for tag, row in raw.items():
        if not isinstance(tag, str) or not isinstance(row, dict):
            continue
        clean_row: dict[str, int] = {}
        for k in ("resident", "asleep", "host"):
            val = row.get(k)
            if isinstance(val, int) and not isinstance(val, bool):
                clean_row[k] = int(val)
        out[tag] = clean_row
    return out


def sample_cuda_memory_safe(device: Any = None) -> dict[str, Any]:
    """Query CUDA memory safely without ever raising or masking a primary error."""
    idx: int | None = None
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return {
                "free_bytes": None,
                "total_bytes": None,
                "torch_allocated_bytes": None,
                "torch_reserved_bytes": None,
            }
        idx = device.index
    elif isinstance(device, int):
        idx = device
    elif isinstance(device, str) and device.startswith("cuda"):
        parts = device.split(":", 1)
        idx = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else None

    if not torch.cuda.is_available():
        return {
            "free_bytes": None,
            "total_bytes": None,
            "torch_allocated_bytes": None,
            "torch_reserved_bytes": None,
        }
    try:
        if idx is None:
            idx = int(torch.cuda.current_device())
        free_b, total_b = torch.cuda.mem_get_info(idx)
        alloc_b = int(torch.cuda.memory_allocated(idx))
        res_b = int(torch.cuda.memory_reserved(idx))
        _LAST_MEM_SAMPLE[idx] = (
            time.monotonic(),
            int(free_b),
            int(total_b),
            alloc_b,
            res_b,
        )
        return {
            "free_bytes": int(free_b),
            "total_bytes": int(total_b),
            "torch_allocated_bytes": alloc_b,
            "torch_reserved_bytes": res_b,
        }
    except BaseException as err:
        cached = _LAST_MEM_SAMPLE.get(idx if idx is not None else 0)
        if cached is not None:
            ts, free_b, total_b, alloc_b, res_b = cached
            return {
                "free_bytes": free_b,
                "total_bytes": total_b,
                "torch_allocated_bytes": alloc_b,
                "torch_reserved_bytes": res_b,
                "mem_sample_stale_s": round(max(0.0, time.monotonic() - ts), 3),
                "mem_query_error": type(err).__name__,
            }
        return {
            "free_bytes": None,
            "total_bytes": None,
            "torch_allocated_bytes": None,
            "torch_reserved_bytes": None,
            "mem_query_error": type(err).__name__,
        }


def safe_error_summary(exc: BaseException) -> str:
    """Return a bounded, request-free summary for cross-process status."""
    api, code = find_cuda_graph_error(exc)
    if api is not None and code is not None:
        return f"{type(exc).__name__}(api={api}, code={code})"
    frames = extract_safe_frames(exc)
    site = f"{frames[-1][0]}:{frames[-1][1]}:{frames[-1][2]}" if frames else "unknown"
    return f"{type(exc).__name__}@{site}"


def _collect_engine_context(engine: Any) -> dict[str, Any]:
    ctx: dict[str, Any] = {}
    if engine is None:
        return ctx
    try:
        inner = (
            getattr(engine, "_rank0_engine", None)
            or getattr(engine, "_direct", None)
            or engine
        )
        rank = getattr(inner, "rank", None)
        if isinstance(rank, int) and not isinstance(rank, bool):
            ctx["rank"] = rank
        tp_size = getattr(inner, "tp_size", None)
        if tp_size is None:
            tp_size = getattr(engine, "_tp_size", None)
        if isinstance(tp_size, int) and not isinstance(tp_size, bool):
            ctx["tp_size"] = tp_size
        device = getattr(inner, "device", None)
        if device is not None:
            ctx["device"] = device
        vmm = getattr(inner, "vmm", None)
        if vmm is not None and hasattr(vmm, "tag_stats"):
            ctx["vmm_tag_stats"] = _sanitize_tag_stats(vmm.tag_stats())
        runner = getattr(inner, "cuda_graph_runner", None)
        if runner is not None and hasattr(runner, "_graphs"):
            graphs = runner._graphs
            ctx["captured_graphs"] = len(graphs)
            ctx["instantiated_graphs"] = sum(
                1 for g in graphs.values() if not getattr(g, "is_offloaded", False)
            )
    except BaseException:
        pass
    return ctx


def build_failure_diagnostic(
    exc: BaseException | None,
    *,
    event: str = "engine.step_failure",
    rank: int | None = None,
    tp_size: int | None = None,
    ticket: int | None = None,
    active_ticket: int | None = None,
    engine: Any = None,
    graph_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a strictly request-free JSON-serializable diagnostic payload."""
    eng_ctx = _collect_engine_context(engine)
    attached = getattr(exc, "_keel_diag_context", None) if exc is not None else None
    merged: dict[str, Any] = {}
    sources = (
        eng_ctx,
        attached if isinstance(attached, dict) else {},
        graph_context or {},
    )
    for src in sources:
        for k, v in src.items():
            if k in _SAFE_CONTEXT_KEYS and v is not None:
                merged[k] = v

    api, code = find_cuda_graph_error(exc)
    if api is not None:
        merged["cuda_api"] = api
    if code is not None:
        merged["cuda_code"] = code

    if rank is not None:
        merged["rank"] = int(rank)
    if tp_size is not None:
        merged["tp_size"] = int(tp_size)
    if ticket is not None:
        merged["ticket"] = int(ticket)
    if active_ticket is not None:
        merged["active_ticket"] = int(active_ticket)

    if merged.get("free_bytes") is None and merged.get("total_bytes") is None:
        mem_info = sample_cuda_memory_safe(merged.get("device"))
    else:
        mem_info = {
            "free_bytes": merged.get("free_bytes"),
            "total_bytes": merged.get("total_bytes"),
            "torch_allocated_bytes": merged.get("torch_allocated_bytes"),
            "torch_reserved_bytes": merged.get("torch_reserved_bytes"),
        }

    payload: dict[str, Any] = {
        "event": str(event),
        "pid": os.getpid(),
        "exc_type": type(exc).__name__ if exc is not None else None,
        "rank": merged.get("rank"),
        "tp_size": merged.get("tp_size"),
        "ticket": merged.get("ticket"),
        "active_ticket": merged.get("active_ticket"),
        "mode": merged.get("mode"),
        "bucket_rows": merged.get("bucket_rows"),
        "graph_family": merged.get("graph_family"),
        "cuda_api": merged.get("cuda_api"),
        "cuda_code": merged.get("cuda_code"),
        "was_offloaded": merged.get("was_offloaded"),
        "exec_resident": merged.get("exec_resident"),
        "free_bytes": mem_info.get("free_bytes"),
        "total_bytes": mem_info.get("total_bytes"),
        "torch_allocated_bytes": mem_info.get("torch_allocated_bytes"),
        "torch_reserved_bytes": mem_info.get("torch_reserved_bytes"),
        "vmm_tag_stats": _sanitize_tag_stats(merged.get("vmm_tag_stats")),
        "captured_graphs": merged.get("captured_graphs"),
        "instantiated_graphs": merged.get("instantiated_graphs"),
        "frames": extract_safe_frames(exc),
    }
    if "mem_query_error" in mem_info:
        payload["mem_query_error"] = mem_info["mem_query_error"]
    if "mem_sample_stale_s" in mem_info:
        payload["mem_sample_stale_s"] = mem_info["mem_sample_stale_s"]
    cleanup_errors = (
        getattr(exc, "_keel_cleanup_errors", None) if exc is not None else None
    )
    if isinstance(cleanup_errors, list) and cleanup_errors:
        payload["cleanup_errors"] = cleanup_errors
    return payload


def emit_failure_diagnostic(
    exc: BaseException | None,
    *,
    event: str = "engine.step_failure",
    rank: int | None = None,
    tp_size: int | None = None,
    ticket: int | None = None,
    active_ticket: int | None = None,
    engine: Any = None,
    graph_context: dict[str, Any] | None = None,
    stream: TextIO | None = None,
) -> dict[str, Any]:
    """Write a single-line safe JSON diagnostic to stderr and flush immediately."""
    target = stream if stream is not None else sys.stderr
    try:
        payload = build_failure_diagnostic(
            exc,
            event=event,
            rank=rank,
            tp_size=tp_size,
            ticket=ticket,
            active_ticket=active_ticket,
            engine=engine,
            graph_context=graph_context,
        )
        print(
            json.dumps(payload, separators=(",", ":"), sort_keys=False),
            file=target,
            flush=True,
        )
        return payload
    except BaseException:
        # Diagnostic emission must never mask the primary failure.
        return {}
