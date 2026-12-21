# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint for launching a standalone vLLM-Keel Engine Slave process."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from typing import Any

from vllm.keel.ipc.protocol import ENGINE_FD_ENV, KvLayout
from vllm.keel.models.registry import create_engine, engine_descriptor, list_engines
from vllm.keel.runtime.coordinator import EngineCoordinator, SlaveConn, SlaveListener
from vllm.keel.runtime.tp_worker import TpEngineProxy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m vllm.keel",
        description="Run a standalone Keel Engine Slave process backed by vLLM.",
    )
    parser.add_argument(
        "--model-impl",
        default="dummy",
        help=f"Registered Keel model implementation (available: {', '.join(list_engines())}).",
    )
    parser.add_argument(
        "--model-id",
        default=None,
        help="Model identifier reported in Offer (default depends on implementation).",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Local model checkpoint directory (required for real model implementations).",
    )
    parser.add_argument(
        "--no-draft",
        action="store_true",
        default=None,
        help="Disable MTP/DSpark draft layers when supported by the model implementation.",
    )
    parser.add_argument(
        "--enable-vision",
        action="store_true",
        default=None,
        help="Enable in-process Vision Tower (ViT + Aligner) + GPU prefetch cache (Prefill/Hybrid replicas).",
    )
    parser.add_argument(
        "--prefill-bf16-attn-proj",
        action="store_true",
        default=None,
        help="Pre-dequantize wq_b/wo_a/wo_b FP8 weights to BF16 for Prefill cuBLAS GEMM (Prefill replicas only).",
    )
    parser.add_argument(
        "--enable-cuda-graph",
        action="store_true",
        default=None,
        help="Enable CUDA Graph capture and replay for Decode / SpecDraft / SpecVerify buckets.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=None,
        help="Initialize engine config/workspace without loading safetensors weights.",
    )
    parser.add_argument(
        "--uds",
        default=None,
        help="Listen on this Unix domain socket path instead of adopting KEEL_ENGINE_FD.",
    )
    parser.add_argument(
        "--layout",
        choices=[KvLayout.LAYER_MAJOR.value, KvLayout.SLOT_MAJOR.value],
        default=None,
        help="KV cache pool layout advertised to Master.",
    )
    parser.add_argument(
        "--tp", type=int, default=1, help="Tensor-parallel worker count."
    )
    rank0_grp = parser.add_mutually_exclusive_group()
    rank0_grp.add_argument(
        "--in-process-rank0",
        dest="in_process_rank0",
        action="store_true",
        default=None,
        help="Run Rank 0 in-process inside the Coordinator when --tp > 1 (default ON; override via KEEL_TP_IN_PROCESS_RANK0=0).",
    )
    rank0_grp.add_argument(
        "--no-in-process-rank0",
        dest="in_process_rank0",
        action="store_false",
        help="Spawn Rank 0 as a separate worker subprocess instead of folding it into the Coordinator.",
    )
    parser.add_argument("--page-tokens", type=int)
    parser.add_argument("--vocab-size", type=int)
    parser.add_argument("--max-seqs", type=int)
    parser.add_argument("--max-batch-tokens", type=int)
    parser.add_argument("--slot-bytes", type=int)
    parser.add_argument(
        "--available-kv-bytes",
        type=int,
        default=None,
        help="Total KV ceiling per device, subject to measured free space and private reserves.",
    )
    parser.add_argument(
        "--idle-gpu-utilization",
        type=float,
        default=None,
        help=(
            "Expected idle GPU utilization ratio relative to peak power in (0, 1] "
            "(0 or omitted disables in-process GPU keepalive)."
        ),
    )
    parser.add_argument(
        "--config-json",
        default=None,
        help="Engine options as JSON. Explicit CLI flags override JSON and model defaults.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        policy = engine_descriptor(args.model_impl).runtime
    except KeyError as exc:
        parser.error(str(exc))

    engine_kwargs: dict[str, Any] = {}
    if args.config_json is not None:
        try:
            extra = json.loads(args.config_json)
        except ValueError as exc:
            parser.error(f"invalid --config-json: {exc}")
        if not isinstance(extra, dict):
            parser.error("--config-json must decode to a JSON object")
        engine_kwargs.update(extra)

    if reserved := {"rank", "tp_size"} & engine_kwargs.keys():
        parser.error(f"--config-json cannot set worker arguments: {sorted(reserved)}")
    # Leave unspecified values to the factory, including model-specific dimensions.
    for key in (
        "layout",
        "page_tokens",
        "vocab_size",
        "max_seqs",
        "max_batch_tokens",
        "slot_bytes",
        "available_kv_bytes",
        "model_id",
        "model_path",
        "enable_vision",
        "prefill_bf16_attn_proj",
        "enable_cuda_graph",
        "dry_run",
        "idle_gpu_utilization",
    ):
        value = getattr(args, key)
        if value is not None:
            engine_kwargs[key] = value
    if args.no_draft:
        engine_kwargs["enable_draft"] = False

    if "idle_gpu_utilization" in engine_kwargs:
        from vllm.keel.runtime.gpu_idle import validate_idle_gpu_utilization

        try:
            idle = validate_idle_gpu_utilization(
                engine_kwargs.pop("idle_gpu_utilization")
            )
        except ValueError as exc:
            parser.error(str(exc))
        if idle is not None:
            engine_kwargs["idle_gpu_utilization"] = idle
        elif policy.owns_tp:
            engine_kwargs["idle_gpu_utilization"] = 0.0

    if policy.owns_tp and args.tp != 1:
        parser.error(
            f"{args.model_impl} owns its TP group. Configure it via --config-json"
        )
    if policy.headless_member and policy.headless_member(engine_kwargs):
        if args.uds is not None or ENGINE_FD_ENV in os.environ:
            parser.error("headless members cannot own a Keel IPC endpoint")
        if policy.run_member is None:
            parser.error("engine has no headless member runner")
        policy.run_member(**engine_kwargs)
        return 0
    if policy.worker_gc is not None and not engine_kwargs.get("dry_run"):
        engine_kwargs.setdefault("freeze_static_heap", True)
    if args.uds is None and ENGINE_FD_ENV in os.environ:
        os.set_inheritable(int(os.environ[ENGINE_FD_ENV]), False)
    if args.tp == 1:
        from vllm.keel.runtime.tp_worker import _apply_rank_cpuset

        if not policy.owns_tp:
            _apply_rank_cpuset(0)
        engine = create_engine(args.model_impl, rank=0, tp_size=1, **engine_kwargs)
        if policy.trace_rank_zero:
            engine.enable_step_trace()
    else:
        engine = TpEngineProxy(
            model_impl=args.model_impl,
            tp_size=args.tp,
            engine_kwargs=engine_kwargs,
            in_process_rank0=args.in_process_rank0,
        )

    prev_sigterm = None
    try:

        def _handle_sigterm(_signum: int, _frame: Any) -> None:
            raise SystemExit(0)

        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
    except (ValueError, OSError):
        prev_sigterm = None

    listener: SlaveListener | None = None
    coordinator: EngineCoordinator | None = None
    try:
        engine.load_weights()
        if args.uds is not None:
            listener = SlaveListener(args.uds)
            conn = listener.accept()
        else:
            conn = SlaveConn.from_env()
        coordinator = EngineCoordinator(engine, conn)
        coordinator.serve_forever()
    except Exception as exc:
        from vllm.keel.runtime.diagnostics import emit_failure_diagnostic

        if not getattr(exc, "_keel_diag_emitted", False):
            emit_failure_diagnostic(
                exc,
                event="engine.cli_fatal",
                ticket=getattr(coordinator, "last_ticket", None),
                active_ticket=getattr(coordinator, "active_ticket", None),
                engine=engine,
            )
        return 1
    finally:
        try:
            if coordinator is None:
                engine.shutdown(drain=False)
        finally:
            restore = getattr(engine, "restore_worker_gc", None)
            if restore is not None:
                restore()
            if listener is not None:
                listener.close()
            if prev_sigterm is not None:
                try:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                except (ValueError, OSError):
                    pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
