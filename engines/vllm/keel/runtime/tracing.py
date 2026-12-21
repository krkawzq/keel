# SPDX-License-Identifier: Apache-2.0
"""Deferred host and CUDA timings shared by model engines and TP workers."""

from __future__ import annotations

import atexit
import json
import os
import sys
import tempfile
import time
import weakref
from collections import deque
from contextlib import suppress
from contextvars import ContextVar
from typing import Any

from vllm.keel.ipc import codec as c
from vllm.keel.ipc.codec import StepBatch, StepSubmit
from vllm.keel.ipc.protocol import ExecMode

from .env import env_str, parse_bool

_MODE_WIRE_NAMES = {0: "OPS_ONLY", **{mode.value: mode.name for mode in ExecMode}}
_PREFILL_MODES = ("PREFILL", "CHUNKED_PREFILL", "MIXED")


def resolve_bubble_trace_dir() -> str | None:
    """Accept a directory or a boolean selecting the default trace location."""
    value = env_str("KEEL_STEP_BUBBLE_TRACE_DIR")
    if not value:
        return None
    try:
        enabled = parse_bool(value)
    except ValueError:
        return value
    if enabled:
        return os.path.join(tempfile.gettempdir(), "keel_step_bubble_trace")
    return None


def _get_engine_cg_count(engine: Any) -> int:
    if engine is None:
        return 0
    cnt = getattr(engine, "_cg_capture_count", None)
    if isinstance(cnt, int):
        return cnt
    cg_runner = getattr(engine, "cuda_graph_runner", None)
    if cg_runner is not None:
        graphs = getattr(cg_runner, "_graphs", None)
        if graphs is not None:
            try:
                return len(graphs)
            except TypeError:
                pass
    runners = getattr(engine, "_cg_runners", None)
    if runners is not None:
        try:
            return len(runners)
        except TypeError:
            pass
    return 0


def _eager_count(engine: Any) -> int:
    runner = getattr(engine, "cuda_graph_runner", engine)
    return int(getattr(engine, "eager_decode_fallbacks", 0)) + int(
        getattr(runner, "_eager_before_reset", 0)
    )


def _mode_name_from_step(step: StepBatch | None) -> str:
    if step is None:
        return "OPS_ONLY"
    m = step.shape.mode
    if isinstance(m, ExecMode):
        return m.name
    if isinstance(m, int):
        return _MODE_WIRE_NAMES.get(m, f"CUSTOM_{m:#x}")
    return str(m)


current_step_trace: ContextVar[_StepBubbleToken | None] = ContextVar(
    "keel_step_trace", default=None
)


class _StepBubbleToken:
    __slots__ = (
        "step_idx",
        "ticket_id",
        "mode",
        "B",
        "K",
        "n_tokens",
        "op_count",
        "t_start_ns",
        "ts_epoch",
        "gap_us",
        "cg_before",
        "cg_after",
        "engine",
        "eager_before",
        "eager_after",
        "gpu_start_ev",
        "gpu_end_ev",
        "metrics",
        "replays",
        "tracer",
    )

    def __init__(
        self,
        step_idx: int,
        ticket_id: int,
        mode: str,
        B: int,
        K: int,
        n_tokens: int,
        op_count: int,
        t_start_ns: int,
        ts_epoch: float,
        gap_us: float,
        cg_before: int,
        ev_start: Any,
    ) -> None:
        self.step_idx = step_idx
        self.ticket_id = ticket_id
        self.mode = mode
        self.B = B
        self.K = K
        self.n_tokens = n_tokens
        self.op_count = op_count
        self.t_start_ns = t_start_ns
        self.ts_epoch = ts_epoch
        self.gap_us = gap_us
        self.cg_before = cg_before
        self.cg_after = None
        self.engine = None
        self.eager_before = 0
        self.eager_after = None
        self.gpu_start_ev = ev_start
        self.gpu_end_ev = None
        self.metrics = {
            "cpu_submit_us": 0.0,
            "predecessor_retire_us": 0.0,
            "grammar_anchor_us": 0.0,
            "ops_prepare_us": 0.0,
            "mask_sync_fill_us": 0.0,
            "pack_metadata_us": 0.0,
            "draft_pre_retire_us": 0.0,
            "draft_controls_us": 0.0,
            "draft_masks_us": 0.0,
            "sampling_prepare_us": 0.0,
            "member_validate_us": 0.0,
            "mask_fallback_members": 0,
            "mask_host_members": 0,
            "mask_suffix_members": 0,
            "mask_suffix_rows": 0,
            "draft_previews": 0,
            "suffix_previews": 0,
            "mask_suffix_worker_us": 0.0,
            "aux_prepare_us": 0.0,
            "finalize_cpu_us": 0.0,
            "verify_dispatch": None,
            "target_vw": None,
            "actual_vw": None,
            "actual_B": B,
            "bucket_B": None,
            "draft_K": K,
            "exec_path": "eager",
            "overlap_reject_reason": None,
        }
        self.replays = []
        self.tracer = None

    def add_elapsed(self, field: str, start_ns: int) -> None:
        if field not in self.metrics:
            field = getattr(self.engine, "trace_metric_aliases", {}).get(field, field)
        self.metrics[field] += (time.perf_counter_ns() - start_ns) / 1000

    def timed_finalize(self, finalize):
        def timed():
            start = time.perf_counter_ns()
            try:
                return finalize()
            finally:
                self.add_elapsed("finalize_cpu_us", start)

        return timed

    def launch(self, fn, *args, **kwargs):
        # Retirement can run after a successor has already queued its forward.
        info = (
            self.tracer._cuda_stream_if_ready() if self.mode in _PREFILL_MODES else None
        )
        if info is not None:
            cuda, stream = info
            if self.gpu_start_ev is None:
                self.gpu_start_ev = self.tracer._acquire_event(cuda)
                self.gpu_end_ev = self.tracer._acquire_event(cuda)
                self.gpu_start_ev.record(stream)
        scope = current_step_trace.set(self)
        start = time.perf_counter_ns()
        try:
            return fn(*args, **kwargs)
        finally:
            self.metrics["cpu_submit_us"] += (time.perf_counter_ns() - start) / 1000
            current_step_trace.reset(scope)
            if info is not None:
                self.gpu_end_ev.record(stream)
            # A successor can launch before this token retires.
            self.cg_after = _get_engine_cg_count(self.engine)
            self.eager_after = _eager_count(self.engine)

    def replay(self, graph):
        info = self.tracer._cuda_stream_if_ready()
        if info is None:
            return graph.replay()
        cuda, stream = info
        start = self.tracer._acquire_event(cuda)
        end = self.tracer._acquire_event(cuda)
        start.record(stream)
        graph.replay()
        end.record(stream)
        self.replays.append((start, end))


def _atexit_close_tracer(ref: weakref.ReferenceType[_StepBubbleTracer]) -> None:
    tracer = ref()
    if tracer is not None:
        try:
            tracer.close()
        except Exception:
            pass


class _StepBubbleTracer:
    """Zero-sync deferred step bubble telemetry collector (JSONL + summary JSON).

    Uses pooled deferred ``torch.cuda.Event(enable_timing=True)`` records when
    CUDA is already initialized (NEVER calls ``torch.cuda.synchronize()`` or
    ``cudaDeviceSynchronize()``). Harvests completed events via non-blocking
    ``ev.query()`` on idle gaps, watermark overflow, ``shutdown()``, or ``atexit``.
    """

    def __init__(
        self,
        trace_dir: str,
        *,
        rank: int = 0,
        flush_watermark: int = 256,
        idle_gap_flush_us: float = 5000.0,
    ) -> None:
        self.trace_dir = trace_dir
        self.rank = rank
        self._flush_watermark = max(1, int(flush_watermark))
        self._idle_gap_flush_us = float(idle_gap_flush_us)
        self._step_idx = 0
        self._last_end_ns = 0
        self._pending: deque[tuple[Any, ...]] = deque()
        self._event_pool: list[Any] = []
        self._prev_replay_end: Any = None
        self._swmr_wait_ns = 0
        self._hold_flush = False
        self._flush_due = False
        self._last_receipt: dict[str, Any] | None = None
        self._stats: dict[tuple[str, int, int], list[Any]] = {}
        self.flushed_records = 0
        self._closed = False

        os.makedirs(trace_dir, exist_ok=True)
        pid = os.getpid()
        self.trace_path = os.path.join(
            trace_dir, f"step_bubble_pid{pid}_rank{rank}.jsonl"
        )
        self.summary_path = os.path.join(
            trace_dir, f"step_bubble_summary_pid{pid}_rank{rank}.json"
        )
        self._fh = open(self.trace_path, "a", encoding="utf-8", buffering=65536)
        self._atexit_cb = lambda ref=weakref.ref(self): _atexit_close_tracer(ref)
        atexit.register(self._atexit_cb)

    def _cuda_stream_if_ready(self) -> tuple[Any, Any] | None:
        torch_mod = sys.modules.get("torch")
        if torch_mod is None:
            return None
        cuda_mod = getattr(torch_mod, "cuda", None)
        if cuda_mod is None or not cuda_mod.is_initialized():
            return None
        try:
            return cuda_mod, cuda_mod.current_stream()
        except Exception:
            return None

    def _acquire_event(self, cuda_mod: Any) -> Any:
        if self._event_pool:
            return self._event_pool.pop()
        return cuda_mod.Event(enable_timing=True)

    def _recycle(self, event: Any) -> None:
        if event is not None and len(self._event_pool) < 512:
            self._event_pool.append(event)

    def begin_step(
        self,
        *,
        raw_submit: bytes | None = None,
        batch: StepSubmit | None = None,
        engine: Any = None,
    ) -> _StepBubbleToken:
        t_start_ns = time.perf_counter_ns()
        ts_epoch = time.time()
        gap_us = (
            (t_start_ns - self._last_end_ns) / 1000.0 if self._last_end_ns > 0 else 0.0
        )
        self._step_idx += 1

        if raw_submit is not None:
            batch = c.decode_step_submit(raw_submit)
        if batch is not None:
            tid = int(batch.ticket)
            op_cnt = len(batch.ops)
            step = batch.step
            mode_name = _mode_name_from_step(step)
            if step is not None:
                B = len(step.members)
                n_toks = len(step.tokens)
                K = max((int(m.spec_width) for m in step.members), default=0)
            else:
                B, n_toks, K = 0, 0, 0
        else:
            tid, op_cnt, mode_name, B, n_toks, K = 0, 0, "UNKNOWN", 0, 0, 0

        cg_before = _get_engine_cg_count(engine)
        ev_start = None
        cuda_info = None if mode_name in _PREFILL_MODES else self._cuda_stream_if_ready()
        if cuda_info is not None:
            cuda_mod, stream = cuda_info
            ev_start = self._acquire_event(cuda_mod)
            ev_start.record(stream)

        token = _StepBubbleToken(
            step_idx=self._step_idx,
            ticket_id=tid,
            mode=mode_name,
            B=B,
            K=K,
            n_tokens=n_toks,
            op_count=op_cnt,
            t_start_ns=t_start_ns,
            ts_epoch=ts_epoch,
            gap_us=gap_us,
            cg_before=cg_before,
            ev_start=ev_start,
        )
        token.tracer = self
        token.engine = engine
        if engine is None:
            token.metrics["exec_path"] = None
        token.eager_before = _eager_count(engine)
        return token

    def take_swmr_wait_us(self) -> float:
        elapsed = self._swmr_wait_ns
        self._swmr_wait_ns = 0
        return elapsed / 1000.0

    def begin_local_receipt(self) -> None:
        # The final ACK can arrive after the engine has already retired its token.
        self._hold_flush = True
        self._last_receipt = None

    def finish_local_receipt(self) -> None:
        self._hold_flush = False
        if self._last_receipt is not None:
            self._last_receipt["swmr_wait_us"] += self.take_swmr_wait_us()
            self._last_receipt = None
        if self._flush_due:
            self._flush_due = False
            self.flush()

    def end_step(
        self,
        token: _StepBubbleToken,
        *,
        engine: Any = None,
        swmr_wait_us: float | None = None,
        pipelined: bool = False,
    ) -> None:
        t_end_ns = time.perf_counter_ns()
        self._last_end_ns = t_end_ns
        wall_us = (t_end_ns - token.t_start_ns) / 1000.0
        if engine is None:
            engine = token.engine
        cg_after = token.cg_after
        if cg_after is None:
            cg_after = _get_engine_cg_count(engine)
        cg_new = int(cg_after > token.cg_before)
        after = token.eager_after
        if after is None:
            after = _eager_count(engine)
        eager_fb = after - token.eager_before if after >= token.eager_before else after
        if swmr_wait_us is None:
            swmr_wait_us = self.take_swmr_wait_us()
        token.metrics["swmr_wait_us"] = swmr_wait_us
        if self._hold_flush:
            self._last_receipt = token.metrics

        ev_end = token.gpu_end_ev
        if token.gpu_start_ev is not None and ev_end is None:
            cuda_info = self._cuda_stream_if_ready()
            if cuda_info is not None:
                cuda_mod, stream = cuda_info
                ev_end = self._acquire_event(cuda_mod)
                ev_end.record(stream)

        self._pending.append(
            (
                token.step_idx,
                token.ticket_id,
                token.mode,
                token.B,
                token.K,
                token.n_tokens,
                token.op_count,
                token.gap_us,
                wall_us,
                cg_new,
                1 if pipelined else 0,
                token.gpu_start_ev,
                ev_end,
                token.ts_epoch,
                eager_fb,
                token.metrics,
                token.replays,
            )
        )
        if (
            len(self._pending) >= self._flush_watermark
            or token.gap_us >= self._idle_gap_flush_us
        ):
            if self._hold_flush:
                self._flush_due = True
            else:
                self.flush(force_unready=False)

    def flush(self, *, force_unready: bool = False) -> int:
        """Harvest ready deferred records via non-blocking ``ev.query()`` and write JSONL."""
        if self._closed or not self._pending:
            return 0
        if self._hold_flush and not force_unready:
            self._flush_due = True
            return 0
        lines: list[str] = []
        while self._pending:
            rec = self._pending[0]
            prefill = rec[2] in _PREFILL_MODES
            ev_start = rec[11]
            ev_end = rec[12]
            replay_us = 0.0
            # Bound outstanding events even when the oldest stream never completes.
            must_emit = force_unready or len(self._pending) > max(
                512, self._flush_watermark * 2
            )
            try:
                replay_ready = all(
                    end.query() and start.query() for start, end in rec[-1]
                )
            except Exception:
                replay_ready = False
            else:
                if not replay_ready and not must_emit:
                    break
            gpu_us = 0.0
            boundary = None
            if ev_start is not None and ev_end is not None:
                try:
                    ready = bool(ev_end.query() and ev_start.query())
                except Exception:
                    ready = True
                    ev_start = None
                    ev_end = None
                if not ready:
                    if not must_emit:
                        break
                    # On shutdown/atexit, NEVER call cudaDeviceSynchronize(); emit with gpu_us=0.0.
                    gpu_us = 0.0
                elif ev_start is not None and ev_end is not None:
                    try:
                        gpu_us = max(0.0, float(ev_start.elapsed_time(ev_end)) * 1000.0)
                    except Exception:
                        gpu_us = 0.0
                    if prefill:
                        boundary = (ev_start, ev_end)
                    else:
                        self._recycle(ev_start)
                        self._recycle(ev_end)
            bubble_us = None
            if not prefill and replay_ready and rec[-1]:
                boundary = (rec[-1][0][0], rec[-1][-1][1])
            previous = self._prev_replay_end
            self._prev_replay_end = None
            if boundary is not None:
                if previous is not None:
                    with suppress(Exception):
                        delta_ms = previous.elapsed_time(boundary[0])
                        bubble_us = round(max(0.0, delta_ms * 1000), 2)
                # Keep the last timestamp out of the pool across flush boundaries.
                self._prev_replay_end = boundary[1]
                if prefill:
                    self._recycle(boundary[0])
            self._recycle(previous)
            if replay_ready:
                for start, end in rec[-1]:
                    try:
                        replay_us += max(0.0, start.elapsed_time(end) * 1000)
                    except Exception:
                        replay_ready = False
                    self._recycle(start)
                    if end is not self._prev_replay_end:
                        self._recycle(end)
            self._pending.popleft()

            (
                step_idx,
                ticket_id,
                mode,
                B,
                K,
                n_tokens,
                op_count,
                gap_us,
                wall_us,
                cg_new,
                pipelined,
                _es,
                _ee,
                ts_epoch,
                eager_fb,
                metrics,
                replays,
            ) = rec
            metrics["gpu_replay_us"] = round(replay_us, 2) if replay_ready else None
            metrics["gpu_bubble_us"] = bubble_us
            metrics["swmr_wait_us"] = round(metrics["swmr_wait_us"], 2)
            metrics["target_VW"] = metrics["target_vw"]
            metrics["actual_VW"] = metrics["actual_vw"]
            metrics["replay_count"] = len(replays)
            detail = json.dumps(metrics, separators=(",", ":"))[1:]
            host_us = max(0.0, wall_us - gpu_us) if gpu_us > 0.0 else wall_us

            key = (mode, B, K)
            acc = self._stats.get(key)
            if acc is None:
                # [count, cg_new_sum, gap_sum, host_sum, gpu_sum, wall_sum, gap_max, host_max]
                self._stats[key] = [
                    1,
                    cg_new,
                    gap_us,
                    host_us,
                    gpu_us,
                    wall_us,
                    gap_us,
                    host_us,
                ]
            else:
                acc[0] += 1
                acc[1] += cg_new
                acc[2] += gap_us
                acc[3] += host_us
                acc[4] += gpu_us
                acc[5] += wall_us
                if gap_us > acc[6]:
                    acc[6] = gap_us
                if host_us > acc[7]:
                    acc[7] = host_us

            lines.append(
                f'{{"step":{step_idx},"ts":{ts_epoch:.6f},"ticket_id":{ticket_id},"mode":"{mode}",'
                f'"B":{B},"K":{K},"tokens":{n_tokens},"ops":{op_count},'
                f'"gap_us":{gap_us:.2f},"host_us":{host_us:.2f},"gpu_us":{gpu_us:.2f},'
                f'"wall_us":{wall_us:.2f},'
                f'"cg_new":{cg_new},"eager_fb":{eager_fb},"pipelined":{pipelined},{detail}\n'
            )

        if lines:
            self._fh.writelines(lines)
            self._fh.flush()
            self.flushed_records += len(lines)
        return len(lines)

    def summary(self) -> dict[str, Any]:
        buckets: list[dict[str, Any]] = []
        for (mode, B, K), acc in sorted(self._stats.items()):
            cnt = acc[0]
            buckets.append(
                {
                    "mode": mode,
                    "B": B,
                    "K": K,
                    "count": cnt,
                    "cg_new": acc[1],
                    "gap_us_mean": round(acc[2] / cnt, 2),
                    "gap_us_max": round(acc[6], 2),
                    "host_us_mean": round(acc[3] / cnt, 2),
                    "host_us_max": round(acc[7], 2),
                    "gpu_us_mean": round(acc[4] / cnt, 2),
                    "wall_us_mean": round(acc[5] / cnt, 2),
                }
            )
        return {
            "pid": os.getpid(),
            "rank": self.rank,
            "total_steps": self.flushed_records,
            "buckets": buckets,
        }

    def close(self) -> None:
        if self._closed:
            return
        try:
            self.flush(force_unready=True)
        except Exception:
            pass
        self._closed = True
        self._prev_replay_end = None
        self._pending.clear()
        self._event_pool.clear()
        self._last_receipt = None
        try:
            atexit.unregister(self._atexit_cb)
        except Exception:
            pass
        try:
            self._fh.close()
        except Exception:
            pass
        try:
            with open(self.summary_path, "w", encoding="utf-8") as sf:
                json.dump(self.summary(), sf, indent=2)
        except Exception:
            pass
