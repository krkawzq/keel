# SPDX-License-Identifier: Apache-2.0
"""Pipelined parallel mmap + pinned H2D safetensors loader for DeepSeek V4.1.

Eliminates the ~94,000 tiny single-threaded unpinned synchronous H2D copies of
routed MXFP4 experts by:
1. Reading safetensors shards via ``mmap`` (+ ``MADV_WILLNEED`` lookahead on
   upcoming shards) and parsing JSON headers directly.
2. Slicing each rank's exact TP partition of all experts in a shard in parallel
   across a thread pool (GIL-free NumPy memcpy) into a 2-slot ping-pong pinned
   host staging buffer.
3. Streaming each layer's 4 contiguous expert tensors to GPU on a dedicated
   CUDA copy stream (``non_blocking=True``) completely overlapped with CPU
   slicing of the next shard.
4. Feeding all remaining (~30 per shard) dense tensors from the same open
   ``mmap`` directly into ``model.load_weights()`` with zero extra file opens.

Falls back cleanly to ``model.load_weights(iter_safetensors_weights(...))`` for
any unsupported dtype, non-CUDA device, EP > 1, or when
``KEEL_DEEPSEEK_V41_FAST_LOADER=0``.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import mmap
import os
import re
import struct
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from .model import KeelDeepSeekV41ForCausalLM

logger = logging.getLogger(__name__)

_SAFETENSORS_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
    "F8_E4M3": torch.float8_e4m3fn,
    "F8_E5M2": torch.float8_e5m2,
}
if hasattr(torch, "float8_e8m0fnu"):
    _SAFETENSORS_TO_TORCH_DTYPE["F8_E8M0"] = torch.float8_e8m0fnu

_EXPERT_KEY_RE = re.compile(
    r"^(layers\.(\d+)|mtp\.(\d+))\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$"
)


def fast_loader_enabled() -> bool:
    raw = os.environ.get("KEEL_DEEPSEEK_V41_FAST_LOADER", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _parse_safetensors_header(fd: int) -> tuple[dict[str, Any], int, int]:
    file_sz = os.fstat(fd).st_size
    if file_sz < 8:
        raise ValueError(f"safetensors file too small ({file_sz} bytes)")
    hdr_len = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
    if hdr_len > 100_000_000 or 8 + hdr_len > file_sz:
        raise ValueError(f"invalid safetensors header length {hdr_len} (file_sz={file_sz})")
    hdr = json.loads(os.pread(fd, hdr_len, 8))
    return hdr, 8 + hdr_len, file_sz


class _FastMoELayerTarget:
    __slots__ = (
        "prefix",
        "num_experts",
        "tp_rank",
        "tp_size",
        "full_inter",
        "i_local",
        "i_pad",
        "hidden",
        "w2_pad_cols",
        "w2s_pad_cols",
        "w13_param",
        "w13s_param",
        "w2_param",
        "w2s_param",
        "param_names",
    )

    def __init__(
        self,
        prefix: str,
        num_experts: int,
        tp_rank: int,
        tp_size: int,
        full_inter: int,
        i_local: int,
        i_pad: int,
        hidden: int,
        w2_pad_cols: int,
        w2s_pad_cols: int,
        w13_param: torch.Tensor,
        w13s_param: torch.Tensor,
        w2_param: torch.Tensor,
        w2s_param: torch.Tensor,
        param_names: tuple[str, str, str, str],
    ) -> None:
        self.prefix = prefix
        self.num_experts = num_experts
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.full_inter = full_inter
        self.i_local = i_local
        self.i_pad = i_pad
        self.hidden = hidden
        self.w2_pad_cols = w2_pad_cols
        self.w2s_pad_cols = w2s_pad_cols
        self.w13_param = w13_param
        self.w13s_param = w13s_param
        self.w2_param = w2_param
        self.w2s_param = w2s_param
        self.param_names = param_names


def _collect_fast_moe_targets(
    model: KeelDeepSeekV41ForCausalLM,
) -> dict[str, _FastMoELayerTarget]:
    """Identify all MXFP4 MoE layers eligible for direct pinned-H2D fast loading."""
    cfg = model.cfg
    if cfg.expert_dtype != "fp4":
        return {}

    params_dict = dict(model.named_parameters())
    targets: dict[str, _FastMoELayerTarget] = {}

    def _try_register(ckpt_prefix: str, mod_prefix: str, ffn: Any) -> None:
        experts_outer = getattr(ffn, "experts", None)
        if experts_outer is None:
            return
        experts = getattr(experts_outer, "routed_experts", experts_outer)
        moe_cfg = getattr(experts, "moe_config", None) or getattr(
            experts_outer, "moe_config", None
        )
        if moe_cfg is None:
            return
        if int(getattr(moe_cfg, "ep_size", 1)) != 1:
            return
        tp_size = int(getattr(moe_cfg, "tp_size", 1))
        tp_rank = int(getattr(moe_cfg, "tp_rank", 0))
        if tp_size <= 0 or not (0 <= tp_rank < tp_size):
            return

        w13 = getattr(experts, "w13_weight", None)
        w13s = getattr(experts, "w13_weight_scale", None)
        w2 = getattr(experts, "w2_weight", None)
        w2s = getattr(experts, "w2_weight_scale", None)
        if not (
            isinstance(w13, torch.Tensor)
            and isinstance(w13s, torch.Tensor)
            and isinstance(w2, torch.Tensor)
            and isinstance(w2s, torch.Tensor)
            and w13.is_cuda
            and w13s.is_cuda
            and w2.is_cuda
            and w2s.is_cuda
            and w13.dtype == torch.uint8
            and w13s.dtype == torch.uint8
            and w2.dtype == torch.uint8
            and w2s.dtype == torch.uint8
            and w13.ndim == 3
            and w13s.ndim == 3
            and w2.ndim == 3
            and w2s.ndim == 3
            and w13.is_contiguous()
            and w13s.is_contiguous()
            and w2.is_contiguous()
            and w2s.is_contiguous()
        ):
            return

        full_inter = int(cfg.moe_intermediate_size)
        hidden = int(cfg.hidden_size)
        if full_inter % tp_size != 0 or hidden % 32 != 0:
            return
        i_local = full_inter // tp_size
        if i_local % 32 != 0:
            return
        num_experts = int(w13.shape[0])
        if w13.shape[1] % 2 != 0:
            return
        i_pad = int(w13.shape[1]) // 2
        if i_pad < i_local:
            return
        if (
            int(w13.shape[2]) != hidden // 2
            or tuple(w13s.shape) != (num_experts, 2 * i_pad, hidden // 32)
            or int(w2.shape[0]) != num_experts
            or int(w2.shape[1]) != hidden
            or int(w2.shape[2]) < i_local // 2
            or int(w2s.shape[0]) != num_experts
            or int(w2s.shape[1]) != hidden
            or int(w2s.shape[2]) < i_local // 32
        ):
            return

        # Resolve exact parameter names in `model.named_parameters()` so `loaded` set matches.
        pnames: list[str] = []
        for suffix in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
            cand_routed = f"{mod_prefix}.ffn.experts.routed_experts.{suffix}"
            cand_direct = f"{mod_prefix}.ffn.experts.{suffix}"
            if cand_routed in params_dict:
                pnames.append(cand_routed)
            elif cand_direct in params_dict:
                pnames.append(cand_direct)
            else:
                return
        targets[ckpt_prefix] = _FastMoELayerTarget(
            prefix=ckpt_prefix,
            num_experts=num_experts,
            tp_rank=tp_rank,
            tp_size=tp_size,
            full_inter=full_inter,
            i_local=i_local,
            i_pad=i_pad,
            hidden=hidden,
            w2_pad_cols=int(w2.shape[2]),
            w2s_pad_cols=int(w2s.shape[2]),
            w13_param=w13,
            w13s_param=w13s,
            w2_param=w2,
            w2s_param=w2s,
            param_names=(pnames[0], pnames[1], pnames[2], pnames[3]),
        )

    for idx, layer in enumerate(model.layers):
        ffn = getattr(layer, "ffn", None)
        if ffn is not None:
            _try_register(f"layers.{idx}", f"layers.{idx}", ffn)
    if model.draft is not None:
        for idx, layer in enumerate(model.draft.layers):
            ffn = getattr(layer, "ffn", None)
            if ffn is not None:
                _try_register(f"mtp.{idx}", f"draft.layers.{idx}", ffn)
    return targets


def _resolve_shard_plan(
    model_dir: Path,
    *,
    include_draft: bool,
    include_vision: bool,
    include_confidence_head: bool,
) -> list[tuple[Path, list[str] | None]]:
    from .model import _should_read_checkpoint_key

    index_path = model_dir / "model.safetensors.index.json"
    shard_to_keys: list[tuple[Path, list[str] | None]] = []
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text()).get(
            "weight_map", {}
        )
        by_shard: dict[str, list[str]] = {}
        for key, filename in weight_map.items():
            if _should_read_checkpoint_key(
                key,
                include_draft=include_draft,
                include_vision=include_vision,
                include_confidence_head=include_confidence_head,
            ):
                by_shard.setdefault(filename, []).append(key)
        for filename in sorted(by_shard.keys()):
            shard_to_keys.append((model_dir / filename, by_shard[filename]))
    else:
        shards = sorted(model_dir.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors shards found in {model_dir}")
        for shard in shards:
            shard_to_keys.append((shard, None))
    return shard_to_keys


def _tensor_from_mmap(
    mm: mmap.mmap,
    data_off: int,
    meta: dict[str, Any],
) -> torch.Tensor | None:
    dtype = _SAFETENSORS_TO_TORCH_DTYPE.get(meta.get("dtype", ""))
    if dtype is None:
        return None
    shape = meta.get("shape")
    offsets = meta.get("data_offsets")
    if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
        return None
    start, end = int(offsets[0]), int(offsets[1])
    nbytes = end - start
    if nbytes == 0:
        return torch.empty(shape, dtype=dtype)
    elem_size = torch.empty((), dtype=dtype).element_size()
    if nbytes % elem_size != 0:
        return None
    # `torch.frombuffer` creates a zero-copy CPU tensor view backed by `mm`.
    # Callers must consume/copy before `mm.close()`.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        view = torch.frombuffer(
            mm, dtype=dtype, count=nbytes // elem_size, offset=data_off + start
        )
    return view.view(shape)


def load_weights_fast(
    model: KeelDeepSeekV41ForCausalLM,
    model_dir: str | Path,
    *,
    include_draft: bool = True,
    include_vision: bool = False,
    include_confidence_head: bool = False,
) -> set[str]:
    """Load safetensors checkpoint into ``model`` with pipelined mmap + pinned H2D."""
    from .model import _should_read_checkpoint_key, iter_safetensors_weights

    if not fast_loader_enabled():
        return model.load_weights(
            iter_safetensors_weights(
                model_dir,
                include_draft=include_draft,
                include_vision=include_vision,
                include_confidence_head=include_confidence_head,
            )
        )

    targets = _collect_fast_moe_targets(model)
    if not targets:
        return model.load_weights(
            iter_safetensors_weights(
                model_dir,
                include_draft=include_draft,
                include_vision=include_vision,
                include_confidence_head=include_confidence_head,
            )
        )

    path = Path(model_dir)
    shard_plan = _resolve_shard_plan(
        path,
        include_draft=include_draft,
        include_vision=include_vision,
        include_confidence_head=include_confidence_head,
    )

    sample = next(iter(targets.values()))
    device = sample.w13_param.device
    tp_size = sample.tp_size
    tp_rank = sample.tp_rank
    max_e = max(t.num_experts for t in targets.values())
    max_i_pad = max(t.i_pad for t in targets.values())
    max_w2_cols = max(t.w2_pad_cols for t in targets.values())
    max_w2s_cols = max(t.w2s_pad_cols for t in targets.values())
    hidden = sample.hidden

    prof_enabled = os.environ.get("KEEL_DEEPSEEK_V41_STARTUP_PROFILE", "0").strip() not in (
        "",
        "0",
        "false",
    )
    t_total0 = time.perf_counter()
    t_open = 0.0
    t_slice = 0.0
    t_h2d_wait = 0.0
    t_dense = 0.0

    # Chunked 2-slot ping-pong pinned host staging buffers (64 experts x 2 ~ 586 MB on TP4,
    # 6x smaller than a full-layer buffer -> saves ~2.7s/rank of cudaHostAlloc and starts
    # overlapping H2D immediately after the first 64 experts).
    chunk_e = min(
        max_e,
        max(16, int(os.environ.get("KEEL_DEEPSEEK_V41_LOADER_EXPERT_CHUNK", "64"))),
    )
    t_pin0 = time.perf_counter()
    pin_w13 = [
        torch.empty((chunk_e, 2 * max_i_pad, hidden // 2), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    pin_w13s = [
        torch.empty((chunk_e, 2 * max_i_pad, hidden // 32), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    pin_w2 = [
        torch.empty((chunk_e, hidden, max_w2_cols), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    pin_w2s = [
        torch.empty((chunk_e, hidden, max_w2s_cols), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    pin_w13_np = [t.numpy() for t in pin_w13]
    pin_w13s_np = [t.numpy() for t in pin_w13s]
    pin_w2_np = [t.numpy() for t in pin_w2]
    pin_w2s_np = [t.numpy() for t in pin_w2s]
    t_pin = time.perf_counter() - t_pin0

    copy_stream = torch.cuda.Stream(device=device)
    slot_done = [torch.cuda.Event(), torch.cuda.Event()]
    slot_in_flight = [False, False]
    slot = 0

    default_threads = min(16, max(4, (os.cpu_count() or 16) // max(tp_size * 2, 1)))
    io_threads = int(os.environ.get("KEEL_DEEPSEEK_V41_LOADER_THREADS", str(default_threads)))
    io_threads = max(1, min(32, io_threads))

    loaded_fast: set[str] = set()
    opened_mmaps: dict[int, tuple[int, mmap.mmap, dict[str, Any], int]] = {}

    def _open_shard(idx: int) -> tuple[int, mmap.mmap, dict[str, Any], int]:
        cached = opened_mmaps.pop(idx, None)
        if cached is not None:
            return cached
        shard_path = shard_plan[idx][0]
        fd = os.open(str(shard_path), os.O_RDONLY)
        try:
            hdr, data_off, file_sz = _parse_safetensors_header(fd)
            mm = mmap.mmap(fd, file_sz, access=mmap.ACCESS_READ)
            try:
                mm.madvise(mmap.MADV_WILLNEED)
            except OSError:
                pass
            return fd, mm, hdr, data_off
        except Exception:
            os.close(fd)
            raise

    def _prefetch_shard(idx: int) -> None:
        if idx >= len(shard_plan) or idx in opened_mmaps:
            return
        shard_path = shard_plan[idx][0]
        # Skip prefetching tiny shards or 95 GB engram shards (we only read 4 tiny keys from them).
        try:
            sz = os.path.getsize(shard_path)
            if sz < (64 << 20) or sz > (32 << 30):
                return
            fd = os.open(str(shard_path), os.O_RDONLY)
            try:
                hdr, data_off, file_sz = _parse_safetensors_header(fd)
                mm = mmap.mmap(fd, file_sz, access=mmap.ACCESS_READ)
                try:
                    mm.madvise(mmap.MADV_WILLNEED)
                except OSError:
                    pass
                opened_mmaps[idx] = (fd, mm, hdr, data_off)
            except Exception:
                os.close(fd)
        except OSError:
            pass

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=io_threads)
    try:
        def _iter_dense_and_stream_experts() -> Any:
            nonlocal slot, t_open, t_slice, t_h2d_wait, t_dense
            for s_idx, (shard_path, planned_keys) in enumerate(shard_plan):
                t0 = time.perf_counter()
                # Issue non-blocking MADV_WILLNEED lookahead for the next shard while slicing this one.
                _prefetch_shard(s_idx + 1)
                fd, mm, hdr, data_off = _open_shard(s_idx)
                t_open += time.perf_counter() - t0
                arr = None
                try:
                    iter_keys = (
                        planned_keys
                        if planned_keys is not None
                        else [
                            k
                            for k in hdr.keys()
                            if k != "__metadata__"
                            and _should_read_checkpoint_key(
                                k,
                                include_draft=include_draft,
                                include_vision=include_vision,
                                include_confidence_head=include_confidence_head,
                            )
                        ]
                    )

                    # Group eligible fast-path expert tensors by layer prefix.
                    by_layer: dict[str, list[tuple[int, str, bool, int, int]]] = {}
                    other_keys: list[str] = []

                    for key in iter_keys:
                        meta = hdr.get(key)
                        if meta is None:
                            continue
                        if ".ffn.experts." in key:
                            parts = key.split(".")
                            # Expect `layers.<L>.ffn.experts.<E>.<w1|w2|w3>.<weight|scale>`
                            # or `mtp.<L>.ffn.experts.<E>.<w1|w2|w3>.<weight|scale>`.
                            if len(parts) == 7 and parts[0] in ("layers", "mtp"):
                                ckpt_prefix = f"{parts[0]}.{parts[1]}"
                                tgt = targets.get(ckpt_prefix)
                                wname = parts[5]
                                suf = parts[6]
                                if (
                                    tgt is not None
                                    and wname in ("w1", "w2", "w3")
                                    and suf in ("weight", "scale")
                                ):
                                    try:
                                        eid = int(parts[4])
                                    except ValueError:
                                        eid = -1
                                    is_scale = suf == "scale"
                                    dt = meta.get("dtype")
                                    shp = meta.get("shape")
                                    offs = meta.get("data_offsets")
                                    ok = (
                                        0 <= eid < tgt.num_experts
                                        and isinstance(offs, list)
                                        and len(offs) == 2
                                    )
                                    if ok:
                                        if wname != "w2":
                                            if is_scale:
                                                ok = dt in ("F8_E8M0", "U8") and shp == [
                                                    tgt.full_inter,
                                                    tgt.hidden // 32,
                                                ]
                                            else:
                                                ok = dt in ("I8", "U8") and shp == [
                                                    tgt.full_inter,
                                                    tgt.hidden // 2,
                                                ]
                                        else:
                                            if is_scale:
                                                ok = dt in ("F8_E8M0", "U8") and shp == [
                                                    tgt.hidden,
                                                    tgt.full_inter // 32,
                                                ]
                                            else:
                                                ok = dt in ("I8", "U8") and shp == [
                                                    tgt.hidden,
                                                    tgt.full_inter // 2,
                                                ]
                                    if ok:
                                        by_layer.setdefault(ckpt_prefix, []).append(
                                            (eid, wname, is_scale, int(offs[0]), int(offs[1]))
                                        )
                                        continue
                        other_keys.append(key)

                    if by_layer:
                        arr = np.frombuffer(mm, dtype=np.uint8, offset=data_off)
                        for ckpt_prefix, items in by_layer.items():
                            tgt = targets[ckpt_prefix]
                            if len(items) != tgt.num_experts * 6:
                                for eid, wname, is_scale, _s, _e in items:
                                    suf = "scale" if is_scale else "weight"
                                    other_keys.append(
                                        f"{ckpt_prefix}.ffn.experts.{eid}.{wname}.{suf}"
                                    )
                                continue

                            E = tgt.num_experts
                            i_local = tgt.i_local
                            i_pad = tgt.i_pad
                            r = tgt.tp_rank
                            H = tgt.hidden
                            w13_row_b = H // 2
                            s13_row_b = H // 32
                            w2_full_c = tgt.full_inter // 2
                            w2_loc_c = i_local // 2
                            w2_c0 = r * w2_loc_c
                            w2_c1 = w2_c0 + w2_loc_c
                            s2_full_c = tgt.full_inter // 32
                            s2_loc_c = i_local // 32
                            s2_c0 = r * s2_loc_c
                            s2_c1 = s2_c0 + s2_loc_c
                            w1_b0 = r * i_local * w13_row_b
                            w1_b1 = w1_b0 + i_local * w13_row_b
                            s1_b0 = r * i_local * s13_row_b
                            s1_b1 = s1_b0 + i_local * s13_row_b

                            # Partition items into contiguous expert chunks of `chunk_e`.
                            n_chunks = (E + chunk_e - 1) // chunk_e
                            chunk_items: list[list[tuple[int, str, bool, int, int]]] = [
                                [] for _ in range(n_chunks)
                            ]
                            for it in items:
                                chunk_items[it[0] // chunk_e].append(it)

                            for c_idx, c_list in enumerate(chunk_items):
                                e0 = c_idx * chunk_e
                                e1 = min(E, e0 + chunk_e)
                                ec = e1 - e0
                                if ec <= 0 or not c_list:
                                    continue

                                if slot_in_flight[slot]:
                                    tw0 = time.perf_counter()
                                    slot_done[slot].synchronize()
                                    t_h2d_wait += time.perf_counter() - tw0
                                    slot_in_flight[slot] = False

                                dst_w13 = pin_w13_np[slot][:ec, : 2 * i_pad, :]
                                dst_w13s = pin_w13s_np[slot][:ec, : 2 * i_pad, :]
                                dst_w2 = pin_w2_np[slot][:ec, :, : tgt.w2_pad_cols]
                                dst_w2s = pin_w2s_np[slot][:ec, :, : tgt.w2s_pad_cols]

                                # Zero/unit-fill alignment padding only when padded (e.g. TP8).
                                if i_pad > i_local:
                                    dst_w13[:, i_local:i_pad, :] = 0
                                    dst_w13[:, i_pad + i_local :, :] = 0
                                    dst_w13s[:, i_local:i_pad, :] = 1
                                    dst_w13s[:, i_pad + i_local :, :] = 1
                                if tgt.w2_pad_cols > w2_loc_c:
                                    dst_w2[:, :, w2_loc_c:] = 0
                                if tgt.w2s_pad_cols > s2_loc_c:
                                    dst_w2s[:, :, s2_loc_c:] = 1

                                def _slice_batch(
                                    batch: list[tuple[int, str, bool, int, int]],
                                    _e0: int = e0,
                                    _dst_w13: Any = dst_w13,
                                    _dst_w13s: Any = dst_w13s,
                                    _dst_w2: Any = dst_w2,
                                    _dst_w2s: Any = dst_w2s,
                                ) -> None:
                                    for eid, wname, is_scale, s_off, e_off in batch:
                                        le = eid - _e0
                                        if wname == "w1":
                                            if is_scale:
                                                _dst_w13s[le, :i_local, :] = arr[
                                                    s_off + s1_b0 : s_off + s1_b1
                                                ].reshape(i_local, s13_row_b)
                                            else:
                                                _dst_w13[le, :i_local, :] = arr[
                                                    s_off + w1_b0 : s_off + w1_b1
                                                ].reshape(i_local, w13_row_b)
                                        elif wname == "w3":
                                            if is_scale:
                                                _dst_w13s[
                                                    le, i_pad : i_pad + i_local, :
                                                ] = arr[
                                                    s_off + s1_b0 : s_off + s1_b1
                                                ].reshape(i_local, s13_row_b)
                                            else:
                                                _dst_w13[
                                                    le, i_pad : i_pad + i_local, :
                                                ] = arr[
                                                    s_off + w1_b0 : s_off + w1_b1
                                                ].reshape(i_local, w13_row_b)
                                        else:  # w2
                                            if is_scale:
                                                _dst_w2s[le, :, :s2_loc_c] = arr[
                                                    s_off:e_off
                                                ].reshape(H, s2_full_c)[:, s2_c0:s2_c1]
                                            else:
                                                _dst_w2[le, :, :w2_loc_c] = arr[
                                                    s_off:e_off
                                                ].reshape(H, w2_full_c)[:, w2_c0:w2_c1]

                                ts0 = time.perf_counter()
                                if io_threads == 1 or len(c_list) < 32:
                                    _slice_batch(c_list)
                                else:
                                    step = (len(c_list) + io_threads - 1) // io_threads
                                    futs = [
                                        pool.submit(_slice_batch, c_list[i : i + step])
                                        for i in range(0, len(c_list), step)
                                    ]
                                    for f in futs:
                                        f.result()
                                t_slice += time.perf_counter() - ts0

                                with torch.cuda.stream(copy_stream):
                                    tgt.w13_param.data[e0:e1].copy_(
                                        pin_w13[slot][:ec, : 2 * i_pad, :], non_blocking=True
                                    )
                                    tgt.w13s_param.data[e0:e1].copy_(
                                        pin_w13s[slot][:ec, : 2 * i_pad, :], non_blocking=True
                                    )
                                    tgt.w2_param.data[e0:e1].copy_(
                                        pin_w2[slot][:ec, :, : tgt.w2_pad_cols], non_blocking=True
                                    )
                                    tgt.w2s_param.data[e0:e1].copy_(
                                        pin_w2s[slot][:ec, :, : tgt.w2s_pad_cols], non_blocking=True
                                    )
                                    slot_done[slot].record(copy_stream)
                                slot_in_flight[slot] = True
                                slot ^= 1
                            loaded_fast.update(tgt.param_names)

                    if other_keys:
                        td0 = time.perf_counter()
                        fallback_keys: list[str] = []
                        for k in other_keys:
                            meta = hdr.get(k)
                            if meta is None:
                                continue
                            t = _tensor_from_mmap(mm, data_off, meta)
                            if t is None:
                                fallback_keys.append(k)
                                continue
                            yield k, t
                        if fallback_keys:
                            from safetensors import safe_open

                            with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
                                for k in fallback_keys:
                                    yield k, sf.get_tensor(k)
                        t_dense += time.perf_counter() - td0
                finally:
                    if arr is not None:
                        del arr
                    mm.close()
                    os.close(fd)

        # Run ONE outer `model.load_weights()` across all shards so `params_dict`,
        # `mapper`, and expert mappings are built once instead of once per shard.
        loaded = model.load_weights(_iter_dense_and_stream_experts())
        loaded.update(loaded_fast)

        # Ensure all async H2D copies complete before returning to caller's default stream.
        tw0 = time.perf_counter()
        torch.cuda.current_stream(device).wait_stream(copy_stream)
        copy_stream.synchronize()
        t_h2d_wait += time.perf_counter() - tw0
    finally:
        pool.shutdown(wait=False)
        for fd, mm, _hdr, _off in opened_mmaps.values():
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except OSError:
                pass
        opened_mmaps.clear()

    # Finalize layer 0 mHC broadcast weights (in case shard 0 didn't hit model.load_weights).
    if len(model.layers) > 0:
        model.layers[0].mhc.finalize_broadcast_weights()
    if model.draft is not None and len(model.draft.layers) > 0:
        model.draft.layers[0].mhc.finalize_broadcast_weights()
    if prof_enabled and tp_rank == 0:
        print(
            f"[startup-profile rank0] fast_loader: total={time.perf_counter()-t_total0:.2f}s "
            f"pin_alloc={t_pin:.2f}s open_mmap={t_open:.2f}s slice_cpu={t_slice:.2f}s "
            f"h2d_wait={t_h2d_wait:.2f}s dense_load={t_dense:.2f}s "
            f"(threads={io_threads}, chunk_e={chunk_e})",
            flush=True,
        )
    return loaded
