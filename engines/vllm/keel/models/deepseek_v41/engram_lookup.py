# SPDX-License-Identifier: Apache-2.0
"""Record272 layout, n-gram hashing and direct shared-memory lookup."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.keel.ipc.cuda_vmm import AuxSharedBufferMapping

ENGRAM_RECORD272_BYTES: int = 272
ENGRAM_RECORDS_PER_PAGE: int = 15
ENGRAM_PAGE_BYTES: int = 4096
ENGRAM_RECORD272_HEAD_DIM: int = 256
ENGRAM_RECORD272_SCALE_COLS: int = 8
ENGRAM_RECORD272_PACKED_BYTES: int = ENGRAM_RECORD272_HEAD_DIM + ENGRAM_RECORD272_SCALE_COLS
ENGRAM_DEAD_ID: int = -1


def _record272_cpp_enabled() -> bool:
    raw = os.environ.get("KEEL_ENGRAM_RECORD272_CPP", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _record272_num_threads() -> int:
    raw = os.environ.get("KEEL_ENGRAM_RECORD272_THREADS", "0").strip()
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def record272_offset(row: int) -> int:
    """Byte offset of ``row`` in keel's Record272 SHM export (15 records / 4 KiB page)."""
    return (row // ENGRAM_RECORDS_PER_PAGE) * ENGRAM_PAGE_BYTES + (
        row % ENGRAM_RECORDS_PER_PAGE
    ) * ENGRAM_RECORD272_BYTES


def packed_record272_bytes(rows: int) -> int:
    """Total byte length of a Record272 SHM layer with ``rows`` embeddings."""
    pages = (max(0, int(rows)) + ENGRAM_RECORDS_PER_PAGE - 1) // ENGRAM_RECORDS_PER_PAGE
    return max(1, pages) * ENGRAM_PAGE_BYTES


def _engram_is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin primality test matching Rust ``hash.rs::is_prime``."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d = n - 1
    r = 0
    while (d & 1) == 0:
        d >>= 1
        r += 1
    for a in (2, 7, 61):
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        composite = True
        for _ in range(max(0, r - 1)):
            x = (x * x) % n
            if x == n - 1:
                composite = False
                break
        if composite:
            return False
    return True


def _engram_find_next_prime(start: int, seen: set[int]) -> int:
    cand = int(start) + 1
    while not _engram_is_prime(cand) or cand in seen:
        cand += 1
    return cand


def engram_default_multipliers(
    layer_ids: Sequence[int],
    max_ngram_size: int,
    compressed_vocab_size: int,
) -> list[list[int]]:
    """Bit-exact odd hash multipliers matching Rust ``hash.rs::default_multipliers``."""
    i64_max = (1 << 63) - 1
    bound = max(1, (i64_max // max(1, int(compressed_vocab_size))) // 2)
    out: list[list[int]] = []
    for lid in layer_ids:
        rng = np.random.default_rng(10007 * int(lid))
        vals = rng.integers(0, bound, size=(int(max_ngram_size),), dtype=np.int64) * 2 + 1
        out.append([int(v) for v in vals.tolist()])
    return out


@dataclass(frozen=True)
class Record272LayoutConfig:
    """Layout configuration mirroring Rust ``EngramLayoutConfig``."""

    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    max_ngram_size: int
    n_heads: int
    head_dim: int
    engram_vocab_size: int
    compressed_vocab_size: int
    pad_token_id: int
    token_map: tuple[int, ...] | np.ndarray
    dead_token_ids: tuple[int, ...] = ()
    multipliers: tuple[tuple[int, ...], ...] | None = None


class Record272Hasher:
    """Vectorized NumPy DeepSeek V4.1 N-gram hasher bit-exact with Rust ``EngramHasher``."""

    def __init__(self, cfg: Record272LayoutConfig) -> None:
        if not cfg.layer_ids:
            raise ValueError("engram layer_ids must be non-empty")
        if len(cfg.layer_ids) != len(cfg.num_embeddings):
            raise ValueError("layer_ids and num_embeddings lengths must match")
        if cfg.max_ngram_size < 2 or cfg.n_heads <= 0 or cfg.head_dim <= 0:
            raise ValueError("invalid max_ngram_size / n_heads / head_dim")
        if cfg.head_dim % 32 != 0:
            raise ValueError(f"head_dim {cfg.head_dim} must be a multiple of 32")

        token_map_arr = np.asarray(cfg.token_map, dtype=np.int64)
        if not (0 <= cfg.pad_token_id < token_map_arr.shape[0]):
            raise ValueError("pad_token_id out of range of token_map")

        self.layer_ids = tuple(int(x) for x in cfg.layer_ids)
        self.num_embeddings = tuple(int(x) for x in cfg.num_embeddings)
        self.max_ngram_size = int(cfg.max_ngram_size)
        self.n_heads = int(cfg.n_heads)
        self.n_hash_cols = (self.max_ngram_size - 1) * self.n_heads
        self.head_dim = int(cfg.head_dim)
        self.lookback_depth = self.max_ngram_size - 1
        self.pad_compressed_id = int(token_map_arr[cfg.pad_token_id])
        self.dead_tokens = frozenset(int(t) for t in cfg.dead_token_ids)

        # Build a single vectorized lookup table mapping raw token_id -> compressed_id (or DEAD_ID).
        self._source_lut = token_map_arr.copy()
        for dt in self.dead_tokens:
            if 0 <= dt < self._source_lut.shape[0]:
                self._source_lut[dt] = ENGRAM_DEAD_ID
        self._lut_len = int(self._source_lut.shape[0])

        seen: set[int] = set()
        primes: list[list[int]] = []
        offsets: list[list[int]] = []
        for num_emb in self.num_embeddings:
            layer_primes: list[int] = []
            for _ in range(self.max_ngram_size - 1):
                cur = max(0, int(cfg.engram_vocab_size) - 1)
                for _ in range(self.n_heads):
                    cur = _engram_find_next_prime(cur, seen)
                    seen.add(cur)
                    layer_primes.append(cur)
            layer_offsets: list[int] = []
            running = 0
            for p in layer_primes:
                layer_offsets.append(running)
                running += p
            if running > num_emb:
                raise ValueError(
                    f"sum of prime buckets ({running}) exceeds num_embeddings ({num_emb})"
                )
            primes.append(layer_primes)
            offsets.append(layer_offsets)

        if cfg.multipliers is None or len(cfg.multipliers) == 0:
            mults = engram_default_multipliers(
                self.layer_ids, self.max_ngram_size, cfg.compressed_vocab_size
            )
        else:
            if len(cfg.multipliers) != len(self.layer_ids) or any(
                len(r) != self.max_ngram_size for r in cfg.multipliers
            ):
                raise ValueError("multipliers shape must be [num_layers][max_ngram_size]")
            mults = [[int(v) for v in row] for row in cfg.multipliers]

        self.multipliers = np.asarray(mults, dtype=np.int64)  # [L, max_ngram_size]
        self.primes = np.asarray(primes, dtype=np.int64)  # [L, n_hash_cols]
        self.offsets = np.asarray(offsets, dtype=np.int64)  # [L, n_hash_cols]

    def _map_tokens_vectorized(self, tok_arr: np.ndarray) -> np.ndarray:
        """Map int64 token IDs (possibly < 0 or >= lut_len) to compressed source IDs."""
        out = np.full(tok_arr.shape, self.pad_compressed_id, dtype=np.int64)
        in_range = (tok_arr >= 0) & (tok_arr < self._lut_len)
        if np.any(in_range):
            out[in_range] = self._source_lut[tok_arr[in_range]]
        if self.dead_tokens:
            # Handle any dead token ID >= lut_len cleanly.
            for dt in self.dead_tokens:
                if dt >= self._lut_len:
                    out[tok_arr == dt] = ENGRAM_DEAD_ID
        return out

    def hash_batch(
        self,
        query_starts: Sequence[int] | np.ndarray,
        positions: Sequence[int] | np.ndarray,
        lookback_tokens: Sequence[int] | np.ndarray,
        tokens: Sequence[int] | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized batch N-gram hashing matching Rust ``EngramHasher::hash_token_layer``.

        Returns:
            ``row_ids``: ``uint32`` array of shape ``[num_layers, num_tokens, n_hash_cols]``
            ``active_mask``: ``bool`` array of shape ``[num_tokens]`` (False for dead tokens)
        """
        qstarts = np.asarray(query_starts, dtype=np.int64)
        pos_arr = np.asarray(positions, dtype=np.int64)
        tok_arr = np.asarray(tokens, dtype=np.int64)
        lb_flat = np.asarray(lookback_tokens, dtype=np.int64)

        num_tokens = int(tok_arr.shape[0])
        if pos_arr.shape[0] != num_tokens:
            raise ValueError("positions length must match tokens length")
        if num_tokens == 0 and qstarts.shape[0] == 1:
            if int(qstarts[0]) != 0:
                raise ValueError("query_starts[0] must be 0")
            num_reqs = 0
        elif qstarts.shape[0] < 2:
            raise ValueError("query_starts must have at least 2 entries")
        else:
            num_reqs = int(qstarts.shape[0]) - 1
        if lb_flat.shape[0] != num_reqs * self.lookback_depth:
            raise ValueError("lookback_tokens length mismatch")

        num_layers = len(self.layer_ids)
        if num_tokens == 0:
            return (
                np.empty((num_layers, 0, self.n_hash_cols), dtype=np.uint32),
                np.empty((0,), dtype=np.bool_),
            )

        lb_mat = self._map_tokens_vectorized(lb_flat).reshape(
            num_reqs, self.lookback_depth
        )
        req_lens = np.maximum(0, np.minimum(qstarts[1:], num_tokens) - qstarts[:-1])
        tok_req = np.repeat(np.arange(num_reqs, dtype=np.int64), req_lens)
        if tok_req.shape[0] < num_tokens:
            # Clamp safety if query_starts did not cover trailing tokens.
            tok_req = np.pad(tok_req, (0, num_tokens - tok_req.shape[0]), constant_values=0)
        elif tok_req.shape[0] > num_tokens:
            tok_req = tok_req[:num_tokens]

        chunk_tok0 = qstarts[tok_req]
        chunk_start_pos = pos_arr[np.minimum(chunk_tok0, num_tokens - 1)]
        tok_idx = np.arange(num_tokens, dtype=np.int64)

        tok_sources = self._map_tokens_vectorized(tok_arr)
        active_mask = tok_sources != ENGRAM_DEAD_ID

        # Precompute shift-indexed compressed values once across all layers: [max_ngram_size, T].
        shift_values = np.empty((self.max_ngram_size, num_tokens), dtype=np.int64)
        blocked = np.zeros((num_tokens,), dtype=np.bool_)
        blocked |= (pos_arr < 0) | ~active_mask
        shift_values[0] = np.where(blocked, self.pad_compressed_id, tok_sources)
        for shift in range(1, self.max_ngram_size):
            lb_pos = pos_arr - shift
            in_chunk = lb_pos >= chunk_start_pos
            src = np.full((num_tokens,), self.pad_compressed_id, dtype=np.int64)
            if np.any(in_chunk):
                b_idx = np.maximum(0, tok_idx[in_chunk] - shift)
                src[in_chunk] = tok_sources[b_idx]
            out_chunk = ~in_chunk
            if np.any(out_chunk):
                col = chunk_start_pos[out_chunk] - 1 - lb_pos[out_chunk]
                valid_col = (col >= 0) & (col < self.lookback_depth)
                if np.any(valid_col):
                    out_indices = np.flatnonzero(out_chunk)
                    v_indices = out_indices[valid_col]
                    src[v_indices] = lb_mat[tok_req[v_indices], col[valid_col]]
            blocked |= (lb_pos < 0) | (src == ENGRAM_DEAD_ID)
            shift_values[shift] = np.where(blocked, self.pad_compressed_id, src)

        # Each hash combines a prefix of the same wrapping 64-bit products.
        products = self.multipliers[:, :, None] * shift_values[None, :, :]
        np.bitwise_xor.accumulate(products, axis=1, out=products)
        shape = (num_layers, 1, self.lookback_depth, self.n_heads)
        rolling = products[:, 1:].transpose(0, 2, 1)[..., None]
        rows = rolling % self.primes.reshape(shape)
        rows += self.offsets.reshape(shape)
        return rows.reshape(num_layers, num_tokens, -1).astype(np.uint32), active_mask


class Record272ShmLookup:
    """Direct zero-UDS lookup into keel's read-only exported Record272 SHM tables.

    Compatible with ``TableExportLayout::Record272`` from ``keel-engram-host``:
    each 4 KiB page stores 15 packed 272-byte records (``[0..256)`` FP8 E4M3 codes,
    ``[256..264)`` UE8M0 scales, ``[264..272)`` zero pad).
    """

    def __init__(
        self,
        hasher: Record272Hasher,
        layer_buffers: Sequence[AuxSharedBufferMapping | memoryview | np.ndarray | bytes | bytearray],
        *,
        use_native: bool | None = None,
        num_threads: int | None = None,
    ) -> None:
        if len(layer_buffers) != len(hasher.layer_ids):
            raise ValueError(
                f"expected {len(hasher.layer_ids)} Record272 layer buffers, got {len(layer_buffers)}"
            )
        if hasher.head_dim != ENGRAM_RECORD272_HEAD_DIM:
            raise ValueError(
                f"Record272 requires head_dim={ENGRAM_RECORD272_HEAD_DIM}, got {hasher.head_dim}"
            )
        self.hasher = hasher
        self._backing_refs: list[Any] = list(layer_buffers)
        self._layer_records: list[np.ndarray] = []
        self._layer_raw_ptrs: list[int] = []
        self._layer_byte_lens: list[int] = []
        self._native_handle: int = -1

        for l_idx, (buf, num_emb) in enumerate(zip(layer_buffers, hasher.num_embeddings, strict=True)):
            expected_bytes = packed_record272_bytes(num_emb)
            if isinstance(buf, AuxSharedBufferMapping):
                raw_u8 = buf.uint8_tensor().numpy()
            elif isinstance(buf, np.ndarray):
                raw_u8 = buf.view(np.uint8).reshape(-1)
            else:
                raw_u8 = np.frombuffer(buf, dtype=np.uint8)
            if raw_u8.size < expected_bytes:
                raise ValueError(
                    f"Record272 layer {hasher.layer_ids[l_idx]} buffer too small: "
                    f"need {expected_bytes} bytes for {num_emb} rows, got {raw_u8.size}"
                )
            num_pages = expected_bytes // ENGRAM_PAGE_BYTES
            pages = raw_u8[:expected_bytes].reshape(num_pages, ENGRAM_PAGE_BYTES)
            # Zero-copy [num_pages, 15, 272] view over the 15 records per 4 KiB page.
            usable_bytes = ENGRAM_RECORDS_PER_PAGE * ENGRAM_RECORD272_BYTES
            recs = pages[:, :usable_bytes].reshape(
                num_pages, ENGRAM_RECORDS_PER_PAGE, ENGRAM_RECORD272_BYTES
            )
            self._layer_records.append(recs)
            self._layer_raw_ptrs.append(int(raw_u8.ctypes.data))
            self._layer_byte_lens.append(int(raw_u8.size))

        want_native = _record272_cpp_enabled() if use_native is None else bool(use_native)
        if want_native:
            # Fused Verify and lookup must observe the same native bindings.
            from . import engram

            engram._ensure_native_engram_ops()
            self._native_ops = engram
            if self._native_ops._NATIVE_RECORD272_CREATE is not None:
                dead_oob = [
                    int(d)
                    for d in sorted(hasher.dead_tokens)
                    if d < 0 or d >= hasher._lut_len
                ]
                eff_threads = (
                    int(num_threads) if num_threads is not None else _record272_num_threads()
                )
                self._native_handle = int(
                    self._native_ops._NATIVE_RECORD272_CREATE(
                        torch.tensor(hasher.layer_ids, dtype=torch.int64),
                        torch.tensor(hasher.num_embeddings, dtype=torch.int64),
                        int(hasher.max_ngram_size),
                        int(hasher.n_heads),
                        int(hasher.head_dim),
                        int(hasher.pad_compressed_id),
                        torch.from_numpy(np.ascontiguousarray(hasher._source_lut, dtype=np.int64)),
                        torch.tensor(dead_oob, dtype=torch.int64),
                        torch.from_numpy(
                            np.ascontiguousarray(hasher.multipliers.reshape(-1), dtype=np.int64)
                        ),
                        torch.from_numpy(
                            np.ascontiguousarray(hasher.primes.reshape(-1), dtype=np.int64)
                        ),
                        torch.from_numpy(
                            np.ascontiguousarray(hasher.offsets.reshape(-1), dtype=np.int64)
                        ),
                        torch.tensor(self._layer_raw_ptrs, dtype=torch.int64),
                        torch.tensor(self._layer_byte_lens, dtype=torch.int64),
                        eff_threads,
                    )
                )

    @property
    def has_native_cpp(self) -> bool:
        return self._native_handle >= 0

    def close(self) -> None:
        h = getattr(self, "_native_handle", -1)
        if h >= 0:
            self._native_handle = -1
            if self._native_ops._NATIVE_RECORD272_CLOSE is not None:
                try:
                    self._native_ops._NATIVE_RECORD272_CLOSE(h)
                except Exception:
                    pass

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def _as_cpu_int_tensor(x: Sequence[int] | np.ndarray | torch.Tensor) -> torch.Tensor:
        if type(x) is torch.Tensor:
            if (
                x.device.type == "cpu"
                and (x.dtype is torch.int64 or x.dtype is torch.int32)
                and x.is_contiguous()
            ):
                return x
        if isinstance(x, torch.Tensor):
            if (
                x.device.type == "cpu"
                and x.dtype in (torch.int32, torch.int64)
                and x.is_contiguous()
            ):
                return x
            t = x.detach()
            if t.device.type != "cpu":
                t = t.to("cpu")
            if t.dtype not in (torch.int32, torch.int64, torch.uint32):
                t = t.to(torch.int64)
            t = t.contiguous()
            align = 8 if t.dtype == torch.int64 else 4
            if t.numel() > 0 and (t.data_ptr() % align) != 0:
                t = t.clone()
            return t
        arr = np.asarray(x)
        if arr.dtype in (np.int32, np.uint32, np.int64):
            arr = np.require(arr, requirements=["C", "A"])
            return torch.from_numpy(arr)
        return torch.from_numpy(np.require(arr, dtype=np.int64, requirements=["C", "A"]))

    def gather_into_pinned(
        self,
        query_starts: Sequence[int] | np.ndarray | torch.Tensor,
        positions: Sequence[int] | np.ndarray | torch.Tensor,
        lookback_tokens: Sequence[int] | np.ndarray | torch.Tensor,
        tokens: Sequence[int] | np.ndarray | torch.Tensor,
        out_rows_pin: torch.Tensor,
        out_mask_pin: torch.Tensor | None = None,
        *,
        layer_idx: int = -1,
    ) -> int:
        """No-GIL C++ hash + Record272 264-byte gather directly into pinned staging."""
        if (
            self._native_handle >= 0
            and self._native_ops._NATIVE_RECORD272_GATHER is not None
        ):
            return int(
                self._native_ops._NATIVE_RECORD272_GATHER(
                    self._native_handle,
                    self._as_cpu_int_tensor(query_starts),
                    self._as_cpu_int_tensor(positions),
                    self._as_cpu_int_tensor(lookback_tokens),
                    self._as_cpu_int_tensor(tokens),
                    out_rows_pin,
                    out_mask_pin,
                    int(layer_idx),
                )
            )
        # Fallback to Python/NumPy path.
        rows_np, mask_np = self.gather_packed_fp8(
            query_starts, positions, lookback_tokens, tokens
        )
        num_tokens = int(mask_np.shape[0])
        if num_tokens > 0:
            if layer_idx >= 0:
                if out_rows_pin.ndim == 3:
                    out_rows_pin[:num_tokens].copy_(torch.from_numpy(rows_np[layer_idx]))
                else:
                    out_rows_pin[layer_idx, :num_tokens].copy_(
                        torch.from_numpy(rows_np[layer_idx])
                    )
            else:
                out_rows_pin[: rows_np.shape[0], :num_tokens].copy_(torch.from_numpy(rows_np))
            if out_mask_pin is not None:
                out_mask_pin[:num_tokens].copy_(torch.from_numpy(mask_np))
        return num_tokens

    def submit_async(
        self,
        query_starts: Sequence[int] | np.ndarray | torch.Tensor,
        positions: Sequence[int] | np.ndarray | torch.Tensor,
        lookback_tokens: Sequence[int] | np.ndarray | torch.Tensor,
        tokens: Sequence[int] | np.ndarray | torch.Tensor,
        out_rows_pin: torch.Tensor,
        out_mask_pin: torch.Tensor | None,
        ready_flags_pin: torch.Tensor,
        target_seq: int,
        *,
        cuda_d2h_event: Any | None = None,
    ) -> int:
        """Submit non-blocking no-GIL C++ Layer-1-first Record272 gather for Layer-0 hiding."""
        ev_ptr = int(getattr(cuda_d2h_event, "cuda_event", 0)) if cuda_d2h_event is not None else 0
        submit_op = self._native_ops._NATIVE_RECORD272_SUBMIT_ASYNC
        if (
            self._native_handle >= 0
            and submit_op is not None
            and self._native_ops._NATIVE_RECORD272_WAIT_ASYNC is not None
        ):
            if cuda_d2h_event is not None and not ev_ptr:
                cuda_d2h_event.synchronize()
            as_t = self._as_cpu_int_tensor
            tok_t = (
                tokens
                if (ev_ptr != 0 and isinstance(tokens, torch.Tensor) and tokens.device.type == "cpu")
                else as_t(tokens)
            )
            return int(
                submit_op(
                    self._native_handle,
                    as_t(query_starts),
                    as_t(positions),
                    as_t(lookback_tokens),
                    tok_t,
                    out_rows_pin,
                    out_mask_pin,
                    ready_flags_pin,
                    int(target_seq),
                    ev_ptr,
                )
            )
        # Synchronous fallback if native C++ async worker is unavailable.
        if cuda_d2h_event is not None:
            cuda_d2h_event.synchronize()
        self.gather_into_pinned(
            query_starts, positions, lookback_tokens, tokens, out_rows_pin, out_mask_pin
        )
        ready_flags_pin[: len(self.hasher.layer_ids)].fill_(int(target_seq))
        return 0

    def wait_async(self, job_id: int = 0) -> None:
        """Wait for background C++ Record272 job to complete and re-raise any error."""
        if (
            self._native_handle >= 0
            and self._native_ops._NATIVE_RECORD272_WAIT_ASYNC is not None
        ):
            self._native_ops._NATIVE_RECORD272_WAIT_ASYNC(self._native_handle, int(job_id))

    @classmethod
    def from_aux_buffers(
        cls,
        cfg: Record272LayoutConfig,
        layer_mappings: dict[int, AuxSharedBufferMapping],
    ) -> Record272ShmLookup:
        hasher = Record272Hasher(cfg)
        ordered = [layer_mappings[lid] for lid in hasher.layer_ids]
        return cls(hasher, ordered)

    def gather_records272(self, layer_idx: int, row_ids: np.ndarray) -> np.ndarray:
        """Gather full 272-byte records ``[..., 272]`` uint8 for ``layer_idx``."""
        rids = np.asarray(row_ids, dtype=np.int64)
        page_ids = rids // ENGRAM_RECORDS_PER_PAGE
        slot_ids = rids % ENGRAM_RECORDS_PER_PAGE
        return self._layer_records[layer_idx][page_ids, slot_ids]

    def gather_packed_fp8(
        self,
        query_starts: Sequence[int] | np.ndarray,
        positions: Sequence[int] | np.ndarray,
        lookback_tokens: Sequence[int] | np.ndarray,
        tokens: Sequence[int] | np.ndarray,
        *,
        out_rows: np.ndarray | None = None,
        out_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hash + gather packed FP8+UE8M0 rows ``[L, T, C, 264]`` & mask ``[T]`` without UDS."""
        num_layers = len(self.hasher.layer_ids)
        n_cols = self.hasher.n_hash_cols
        num_tokens = (
            int(tokens.numel())
            if isinstance(tokens, torch.Tensor)
            else int(len(tokens))
        )
        expected_shape = (num_layers, num_tokens, n_cols, ENGRAM_RECORD272_PACKED_BYTES)
        if out_rows is not None:
            if out_rows.shape != expected_shape or out_rows.dtype != np.uint8:
                raise ValueError(f"out_rows must have shape {expected_shape} uint8")
            rows_buf = out_rows
        else:
            rows_buf = np.empty(expected_shape, dtype=np.uint8)

        if out_mask is not None:
            if out_mask.shape != (num_tokens,) or out_mask.dtype != np.bool_:
                raise ValueError(f"out_mask must have shape ({num_tokens},) bool")
            mask_buf = out_mask
        else:
            mask_buf = np.empty((num_tokens,), dtype=np.bool_)

        if (
            self._native_handle >= 0
            and self._native_ops._NATIVE_RECORD272_GATHER is not None
            and rows_buf.flags.c_contiguous
            and mask_buf.flags.c_contiguous
        ):
            self._native_ops._NATIVE_RECORD272_GATHER(
                self._native_handle,
                self._as_cpu_int_tensor(query_starts),
                self._as_cpu_int_tensor(positions),
                self._as_cpu_int_tensor(lookback_tokens),
                self._as_cpu_int_tensor(tokens),
                torch.from_numpy(rows_buf),
                torch.from_numpy(mask_buf),
                -1,
            )
            return rows_buf, mask_buf

        row_ids, active_mask = self.hasher.hash_batch(
            query_starts, positions, lookback_tokens, tokens
        )
        if num_tokens > 0:
            for l_idx in range(num_layers):
                rids = row_ids[l_idx].astype(np.int64, copy=False)
                page_ids = rids // ENGRAM_RECORDS_PER_PAGE
                slot_ids = rids % ENGRAM_RECORDS_PER_PAGE
                rows_buf[l_idx] = self._layer_records[l_idx][
                    page_ids, slot_ids, :ENGRAM_RECORD272_PACKED_BYTES
                ]

        mask_buf[:] = active_mask
        return rows_buf, mask_buf
