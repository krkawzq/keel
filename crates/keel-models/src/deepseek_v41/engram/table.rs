//! Node-wide read-only Host RAM Engram tables and multi-threaded parallel gather.
//!
//! One `EngramTableStore` instance lives in `keel-engram-host`, holding the single
//! Host RAM copy of all Engram layers (zero GPU VRAM, zero per-replica duplication).

use keel_multithread::IndexedPool;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;

use serde::Deserialize;

use super::EngramRowFormat;
use super::hash::EngramHasher;

/// Packed 272-byte row record layout:
/// `[0..256)` E4M3 codes, `[256..264)` UE8M0 scales, `[264..272)` zero pad.
/// 15 records pack into one 4 KiB page so no row straddles a page boundary.
pub const ENGRAM_RECORD272_BYTES: usize = 272;
pub const ENGRAM_RECORDS_PER_PAGE: usize = 15;
pub const ENGRAM_PAGE_BYTES: usize = 4096;

#[inline]
pub const fn record272_offset(row: usize) -> usize {
    (row / ENGRAM_RECORDS_PER_PAGE) * ENGRAM_PAGE_BYTES
        + (row % ENGRAM_RECORDS_PER_PAGE) * ENGRAM_RECORD272_BYTES
}

#[inline]
pub const fn packed_record272_bytes(rows: usize) -> usize {
    rows.div_ceil(ENGRAM_RECORDS_PER_PAGE) * ENGRAM_PAGE_BYTES
}

/// Read-only sealed shared-memory export of one packed 272-byte-record Engram layer.
pub struct ExportedShmLayer {
    pub layer_id: u32,
    pub num_embeddings: usize,
    pub head_dim: usize,
    pub scale_cols: usize,
    pub record_bytes: usize,
    pub records_per_page: usize,
    pub byte_len: u64,
    pub fd: OwnedFd,
}

#[derive(Clone, Copy)]
struct SharedMutPtr(*mut u8);

// SAFETY: Tasks write strictly disjoint byte ranges `[offset..offset+len)` inside the output buffer.
unsafe impl Sync for SharedMutPtr {}
unsafe impl Send for SharedMutPtr {}

/// Read-only memory backing for a weight or scale tensor.
enum TableBacking {
    Owned(Vec<u8>),
    Mmap { ptr: NonNull<u8>, len: usize },
}

// SAFETY: `Mmap` is immutable read-only memory (`PROT_READ`) owned exclusively by `TableBacking`.
unsafe impl Send for TableBacking {}
unsafe impl Sync for TableBacking {}

impl TableBacking {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v.as_slice(),
            Self::Mmap { ptr, len } => {
                // SAFETY: `ptr` is valid for `len` bytes until Drop.
                unsafe { std::slice::from_raw_parts(ptr.as_ptr(), *len) }
            }
        }
    }
}

impl Drop for TableBacking {
    fn drop(&mut self) {
        if let Self::Mmap { ptr, len } = self {
            // SAFETY: matches the `mmap` call that created `ptr`/`len`.
            unsafe {
                let _ = libc::munmap(ptr.as_ptr().cast(), *len);
            }
        }
    }
}

/// Read-only seals applied to every `Record272` `memfd` before publishing/mapping.
pub(super) const RECORD272_RO_SEALS: libc::c_int =
    libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;

/// Backing storage for one Engram layer.
///
/// Full-size checkpoints (`head_dim == 256, scale_cols == 8`) live exclusively in one
/// read-only sealed `Record272` `memfd` (15 records per 4 KiB page) shared by both UDS
/// `gather_batch_into` and `export_record272_shm` (`dup()` in O(1), zero RAM duplication).
/// Non-256 synthetic/unit-test tables keep split SoA slices.
enum LayerStorage {
    Record272 {
        fd: OwnedFd,
        backing: TableBacking,
    },
    Split {
        weight_backing: TableBacking,
        weight_offset: usize,
        scale_backing: TableBacking,
        scale_offset: usize,
    },
}

/// One Engram layer's FP8 E4M3 weights and UE8M0 scales in Host RAM.
pub struct LayerTable {
    pub layer_id: u32,
    pub num_embeddings: usize,
    pub head_dim: usize,
    pub scale_cols: usize,
    storage: LayerStorage,
}

impl LayerTable {
    /// Returns `true` when this layer is backed directly by a single sealed `Record272` `memfd`.
    #[inline]
    pub fn is_record272(&self) -> bool {
        matches!(self.storage, LayerStorage::Record272 { .. })
    }

    /// Returns the packed 272-byte record slice (`[256 weights | 8 scales | 8 pad]`) when
    /// backed by `Record272`, or `None` for non-256 split test tables.
    #[inline]
    pub fn record272_row(&self, row_id: usize) -> Option<&[u8]> {
        match &self.storage {
            LayerStorage::Record272 { backing, .. } => {
                let off = record272_offset(row_id);
                Some(&backing.as_slice()[off..off + ENGRAM_RECORD272_BYTES])
            }
            LayerStorage::Split { .. } => None,
        }
    }

    #[inline]
    pub fn weight_row(&self, row_id: usize) -> &[u8] {
        match &self.storage {
            LayerStorage::Record272 { backing, .. } => {
                let off = record272_offset(row_id);
                &backing.as_slice()[off..off + 256]
            }
            LayerStorage::Split {
                weight_backing,
                weight_offset,
                ..
            } => {
                let start = weight_offset + row_id * self.head_dim;
                &weight_backing.as_slice()[start..start + self.head_dim]
            }
        }
    }

    #[inline]
    pub fn scale_row(&self, row_id: usize) -> &[u8] {
        match &self.storage {
            LayerStorage::Record272 { backing, .. } => {
                let off = record272_offset(row_id) + 256;
                &backing.as_slice()[off..off + 8]
            }
            LayerStorage::Split {
                scale_backing,
                scale_offset,
                ..
            } => {
                let start = scale_offset + row_id * self.scale_cols;
                &scale_backing.as_slice()[start..start + self.scale_cols]
            }
        }
    }

    pub fn byte_len(&self) -> usize {
        match &self.storage {
            LayerStorage::Record272 { backing, .. } => backing.as_slice().len(),
            LayerStorage::Split { .. } => self.num_embeddings * (self.head_dim + self.scale_cols),
        }
    }
}

/// Identifies a checkpoint snapshot on the local filesystem. Hashing the small
/// manifests and stat data avoids reading every weight into the page cache.
/// This detects file replacement, not corruption within the weight payload.
pub(crate) fn checkpoint_identity(checkpoint: &Path) -> io::Result<[u8; 32]> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::MetadataExt;
    let mut digest = Sha256::new();
    let mut files = std::fs::read_dir(checkpoint)?
        .map(|item| item.map(|e| e.file_name()))
        .collect::<io::Result<Vec<_>>>()?;
    files.sort();
    let mut has_weights = false;
    for name in files {
        let path = checkpoint.join(&name);
        let part = if name == "config.json" || name == "model.safetensors.index.json" {
            Sha256::digest(std::fs::read(&path)?)
        } else if path.extension().is_some_and(|ext| ext == "safetensors") {
            let meta = path.metadata()?;
            has_weights = true;
            let mut shard = Sha256::new();
            shard.update(meta.dev().to_le_bytes());
            shard.update(meta.ino().to_le_bytes());
            shard.update(meta.len().to_le_bytes());
            shard.update(meta.mtime().to_le_bytes());
            shard.update(meta.mtime_nsec().to_le_bytes());
            shard.finalize()
        } else {
            continue;
        };
        digest.update(name.as_encoded_bytes());
        digest.update([0]);
        digest.update(part);
    }
    if !has_weights {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no safetensors shards in {}", checkpoint.display()),
        ));
    }
    Ok(digest.finalize().into())
}

/// Immutable node-wide Engram table store shared lock-free across all connected replicas.
pub struct EngramTableStore {
    pub(super) checkpoint_id: Option<[u8; 32]>,
    pub(super) meta_path: Option<String>,
    pub hasher: EngramHasher,
    pub layers: Vec<LayerTable>,
    pub num_threads: usize,
    pool: IndexedPool,
}

impl EngramTableStore {
    /// Builds deterministic synthetic tables in Host RAM (for testing and benchmarking).
    ///
    /// When `head_dim == 256` and `scale_cols == 8`, stores each layer directly in a single
    /// sealed `Record272` `memfd` matching full-size checkpoints.
    pub fn synthetic(hasher: EngramHasher, num_threads: usize) -> Self {
        let head_dim = hasher.head_dim;
        let scale_cols = head_dim / 32;
        let layers = if head_dim == 256 && scale_cols == 8 {
            hasher
                .layer_ids
                .iter()
                .zip(&hasher.num_embeddings)
                .map(|(&lid, &num_emb)| {
                    build_synthetic_record272_layer(lid, num_emb)
                        .expect("allocate synthetic Record272 memfd")
                })
                .collect()
        } else {
            hasher
                .layer_ids
                .iter()
                .zip(&hasher.num_embeddings)
                .map(|(&lid, &num_emb)| {
                    let mut weights = vec![0u8; num_emb * head_dim];
                    // Deterministic non-zero FP8 E4M3FN byte pattern (0x38 = 1.0, 0x3c = 1.5, etc.).
                    for row in 0..num_emb {
                        let base = row * head_dim;
                        for c in 0..head_dim {
                            // Valid positive FP8 E4M3FN encodings in [0.25 .. 1.875] (0x28..0x3f).
                            weights[base + c] = 0x28 + (((row + c + lid as usize) % 24) as u8);
                        }
                    }
                    // UE8M0 exponent 127 == 2^0 == 1.0.
                    let scales = vec![127u8; num_emb * scale_cols];
                    LayerTable {
                        layer_id: lid,
                        num_embeddings: num_emb,
                        head_dim,
                        scale_cols,
                        storage: LayerStorage::Split {
                            weight_backing: TableBacking::Owned(weights),
                            weight_offset: 0,
                            scale_backing: TableBacking::Owned(scales),
                            scale_offset: 0,
                        },
                    }
                })
                .collect()
        };
        let num_threads = num_threads.max(1);
        Self {
            checkpoint_id: None,
            meta_path: None,
            hasher,
            layers,
            num_threads,
            pool: IndexedPool::new("keel-engram", num_threads),
        }
    }

    /// Loads `layers.{lid}.engram.embed.{weight,scale}` (or `model.layers.{lid}.engram.embed.*`)
    /// from safetensors shards in `model_dir`.
    ///
    /// Full-size `head_dim=256, scale_cols=8` checkpoints stream directly into a single
    /// read-only sealed `Record272` `memfd` per layer (zero raw SoA duplication).
    pub fn from_safetensors_dir(
        hasher: EngramHasher,
        model_dir: impl AsRef<Path>,
        num_threads: usize,
    ) -> io::Result<Self> {
        let model_dir = model_dir.as_ref();
        Self::from_tables_for_checkpoint(hasher, model_dir, model_dir, num_threads)
    }

    /// Load separate table shards explicitly associated with a model checkpoint.
    ///
    /// Full-size `head_dim=256, scale_cols=8` checkpoints stream directly into a single
    /// read-only sealed `Record272` `memfd` per layer. Non-256 test dimensions fall back to
    /// read-only file `mmap`.
    pub fn from_tables_for_checkpoint(
        hasher: EngramHasher,
        model_dir: &Path,
        checkpoint: &Path,
        num_threads: usize,
    ) -> io::Result<Self> {
        Self::load_tables_impl(hasher, model_dir, checkpoint, num_threads, false)
    }

    /// Stream verified tensor ranges directly into resident host memory before publishing the
    /// socket so random gathers never fault in shard data.
    ///
    /// For `head_dim=256, scale_cols=8`, streams safetensors shards in parallel directly through
    /// the AVX2 `Record272` packer into one sealed read-only `memfd` per layer (zero peak SoA
    /// duplication).
    pub fn resident_for_checkpoint(
        hasher: EngramHasher,
        model_dir: &Path,
        checkpoint: &Path,
        num_threads: usize,
    ) -> io::Result<Self> {
        Self::load_tables_impl(hasher, model_dir, checkpoint, num_threads, true)
    }

    fn load_tables_impl(
        hasher: EngramHasher,
        model_dir: &Path,
        checkpoint: &Path,
        num_threads: usize,
        resident: bool,
    ) -> io::Result<Self> {
        let checkpoint_id = checkpoint_identity(checkpoint)?;
        let shard_entries = index_engram_shards(model_dir)?;
        let head_dim = hasher.head_dim;
        let scale_cols = head_dim / 32;
        let specs = resolve_layer_specs(&hasher, &shard_entries, head_dim)?;
        let layers = if head_dim == 256 && scale_cols == 8 {
            load_layers_record272_streaming(&specs, num_threads)?
        } else if resident {
            read_layers_resident_parallel_split(&specs, head_dim, scale_cols, num_threads)?
        } else {
            let mut out = Vec::with_capacity(specs.len());
            for spec in specs {
                let (weight_backing, weight_offset) =
                    mmap_readonly_file(&spec.w_path, spec.w_file_off, spec.expected_w)?;
                let (scale_backing, scale_offset) =
                    mmap_readonly_file(&spec.s_path, spec.s_file_off, spec.expected_s)?;
                out.push(LayerTable {
                    layer_id: spec.layer_id,
                    num_embeddings: spec.num_embeddings,
                    head_dim,
                    scale_cols,
                    storage: LayerStorage::Split {
                        weight_backing,
                        weight_offset,
                        scale_backing,
                        scale_offset,
                    },
                });
            }
            out
        };
        let num_threads = num_threads.max(1);
        Ok(Self {
            checkpoint_id: Some(checkpoint_id),
            meta_path: None,
            hasher,
            layers,
            num_threads,
            pool: IndexedPool::new("keel-engram", num_threads),
        })
    }

    /// Associates the canonical `engram_meta.json` path with this store so connected
    /// local engines can auto-enable zero-copy `Record272` SHM worker lookups.
    pub fn with_meta_path(mut self, path: impl Into<String>) -> Self {
        self.meta_path = Some(path.into());
        self
    }

    /// Returns `true` when every layer in this store is backed by single-copy `Record272` `memfd`.
    pub fn is_record272(&self) -> bool {
        !self.layers.is_empty() && self.layers.iter().all(LayerTable::is_record272)
    }

    pub fn total_table_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.byte_len() as u64).sum()
    }

    /// Exports all Engram layers as sealed read-only `memfd` objects using the
    /// 272-byte record layout (15 records per 4 KiB page) so GPU ranks can `mmap` and
    /// `cudaHostRegister` the single shared node-wide Host RAM copy without duplication.
    ///
    /// For `Record272`-backed stores this is an O(1) `dup()` per layer with zero copying.
    pub fn export_record272_shm(&self) -> io::Result<Vec<ExportedShmLayer>> {
        let mut out = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            match &layer.storage {
                LayerStorage::Record272 { fd, backing } => {
                    let dup = fd.try_clone()?;
                    out.push(ExportedShmLayer {
                        layer_id: layer.layer_id,
                        num_embeddings: layer.num_embeddings,
                        head_dim: layer.head_dim,
                        scale_cols: layer.scale_cols,
                        record_bytes: ENGRAM_RECORD272_BYTES,
                        records_per_page: ENGRAM_RECORDS_PER_PAGE,
                        byte_len: backing.as_slice().len() as u64,
                        fd: dup,
                    });
                }
                LayerStorage::Split { .. } => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "record272 export requires head_dim=256 and scale_cols=8, got head_dim={} scale_cols={}",
                            layer.head_dim, layer.scale_cols
                        ),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Parallel multi-core N-gram hash + gather directly into `rows_out` & `mask_out`.
    ///
    /// Layout of `rows_out`: `[num_layers, num_tokens, n_hash_cols, bytes_per_head]`.
    /// Layout of `mask_out`: `[num_tokens]` (`1` active text token, `0` dead/image token).
    #[allow(clippy::too_many_arguments)]
    pub fn gather_batch_into(
        &self,
        format: EngramRowFormat,
        query_starts: &[u32],
        positions: &[u64],
        lookback_tokens: &[i32],
        tokens: &[u32],
        rows_out: &mut [u8],
        mask_out: &mut [u8],
    ) -> Result<(usize, usize), String> {
        let num_tokens = tokens.len();
        if positions.len() != num_tokens {
            return Err("positions length must match tokens length".into());
        }
        if query_starts.len() < 2 {
            return Err("query_starts must have at least 2 entries".into());
        }
        let num_reqs = query_starts.len() - 1;
        if num_reqs.checked_mul(self.hasher.lookback_depth) != Some(lookback_tokens.len()) {
            return Err("lookback_tokens length mismatch".into());
        }

        // Hashing uses token offsets for in-chunk lookback. Validate every
        // request before writing either staging slice.
        if query_starts[0] != 0
            || query_starts[num_reqs] as usize != num_tokens
            || !query_starts.is_sorted()
        {
            return Err("query_starts must partition all tokens".into());
        }
        for bounds in query_starts.windows(2) {
            let chunk = &positions[bounds[0] as usize..bounds[1] as usize];
            if chunk.last().is_some_and(|&p| p > i64::MAX as u64)
                || chunk.windows(2).any(|p| p[0].checked_add(1) != Some(p[1]))
            {
                return Err("invalid Engram request positions".into());
            }
        }

        let num_layers = self.layers.len();
        let n_hash_cols = self.hasher.n_hash_cols;
        let head_dim = self.hasher.head_dim;
        let bytes_per_head = format.bytes_per_head(head_dim);
        let overflow = "Engram row extent overflow";
        let token_stride = n_hash_cols.checked_mul(bytes_per_head).ok_or(overflow)?;
        let layer_stride = num_tokens.checked_mul(token_stride).ok_or(overflow)?;
        let total_rows_bytes = num_layers.checked_mul(layer_stride).ok_or(overflow)?;

        if rows_out.len() < total_rows_bytes {
            return Err(format!(
                "staging rows buffer too small: need {total_rows_bytes}, have {}",
                rows_out.len()
            ));
        }
        if mask_out.len() < num_tokens {
            return Err(format!(
                "staging mask buffer too small: need {num_tokens}, have {}",
                mask_out.len()
            ));
        }

        // Compute per-token owning request and active mask once.
        let mut tok_req = vec![0usize; num_tokens];
        for r in 0..num_reqs {
            let s = query_starts[r] as usize;
            let e = query_starts[r + 1] as usize;
            for t in s..e {
                tok_req[t] = r;
                mask_out[t] = u8::from(!self.hasher.is_dead_token(tokens[t]));
            }
        }

        if num_tokens == 0 {
            return Ok((0, 0));
        }

        let total_work = num_layers * num_tokens;
        let threads = self.num_threads.min(total_work).max(1);
        let rows_base = SharedMutPtr(rows_out.as_mut_ptr());

        let run_slice = |layer_idx: usize, tok_start: usize, tok_end: usize| {
            let _ = &rows_base;
            let table = &self.layers[layer_idx];
            let mut stack_row_ids = [0u32; 32];
            let mut heap_row_ids = Vec::new();
            let row_ids: &mut [u32] = if n_hash_cols <= stack_row_ids.len() {
                &mut stack_row_ids[..n_hash_cols]
            } else {
                heap_row_ids.resize(n_hash_cols, 0);
                &mut heap_row_ids
            };
            let layer_off = layer_idx * layer_stride;
            for tok_idx in tok_start..tok_end {
                let req_idx = tok_req[tok_idx];
                let chunk_tok0 = query_starts[req_idx] as usize;
                let chunk_start_pos = positions[chunk_tok0] as i64;
                let pos = positions[tok_idx] as i64;
                self.hasher.hash_token_layer(
                    layer_idx,
                    req_idx,
                    tok_idx,
                    chunk_start_pos,
                    pos,
                    tokens,
                    lookback_tokens,
                    row_ids,
                );
                let tok_off = layer_off + tok_idx * token_stride;
                // SAFETY: `(layer_idx, tok_idx)` ranges are strictly disjoint across tasks and
                // bounded by `total_rows_bytes <= rows_out.len()`.
                let dst_tok = unsafe {
                    std::slice::from_raw_parts_mut(rows_base.0.add(tok_off), token_stride)
                };
                const PREFETCH_DIST: usize = 4;
                match &table.storage {
                    LayerStorage::Record272 { backing, .. } => {
                        let base = backing.as_slice();
                        for (col, &rid) in row_ids.iter().enumerate() {
                            #[cfg(target_arch = "x86_64")]
                            if let Some(&next_rid) = row_ids.get(col + PREFETCH_DIST) {
                                let next_off = record272_offset(next_rid as usize);
                                // SAFETY: `_mm_prefetch` is a non-faulting hint on valid slice pointers;
                                // 5 contiguous cache lines cover all 264 bytes (`[256 w | 8 s]`).
                                unsafe {
                                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                                    let p = base.as_ptr().add(next_off).cast::<i8>();
                                    _mm_prefetch(p, _MM_HINT_T0);
                                    _mm_prefetch(p.add(64), _MM_HINT_T0);
                                    _mm_prefetch(p.add(128), _MM_HINT_T0);
                                    _mm_prefetch(p.add(192), _MM_HINT_T0);
                                    _mm_prefetch(p.add(256), _MM_HINT_T0);
                                }
                            }
                            let dst_head =
                                &mut dst_tok[col * bytes_per_head..(col + 1) * bytes_per_head];
                            let off = record272_offset(rid as usize);
                            match format {
                                EngramRowFormat::PackedFp8E8m0 => {
                                    dst_head.copy_from_slice(&base[off..off + 264]);
                                }
                                EngramRowFormat::Bf16 => {
                                    dequant_fp8_e8m0_to_bf16(
                                        &base[off..off + 256],
                                        &base[off + 256..off + 264],
                                        dst_head,
                                    );
                                }
                            }
                        }
                    }
                    LayerStorage::Split { .. } => {
                        for (col, &rid) in row_ids.iter().enumerate() {
                            #[cfg(target_arch = "x86_64")]
                            if let Some(&next_rid) = row_ids.get(col + PREFETCH_DIST) {
                                let next_w = table.weight_row(next_rid as usize);
                                let next_s = table.scale_row(next_rid as usize);
                                // SAFETY: `_mm_prefetch` is a non-faulting hint on valid slice pointers.
                                unsafe {
                                    use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
                                    let w_ptr = next_w.as_ptr().cast::<i8>();
                                    let mut off = 0usize;
                                    while off < next_w.len() {
                                        _mm_prefetch(w_ptr.add(off), _MM_HINT_T0);
                                        off += 64;
                                    }
                                    if !next_s.is_empty() {
                                        _mm_prefetch(next_s.as_ptr().cast::<i8>(), _MM_HINT_T0);
                                    }
                                }
                            }
                            let dst_head =
                                &mut dst_tok[col * bytes_per_head..(col + 1) * bytes_per_head];
                            let w = table.weight_row(rid as usize);
                            let s = table.scale_row(rid as usize);
                            match format {
                                EngramRowFormat::PackedFp8E8m0 => {
                                    dst_head[..head_dim].copy_from_slice(w);
                                    dst_head[head_dim..].copy_from_slice(s);
                                }
                                EngramRowFormat::Bf16 => {
                                    dequant_fp8_e8m0_to_bf16(w, s, dst_head);
                                }
                            }
                        }
                    }
                }
            }
        };

        // Each (layer, token) performs `n_hash_cols` (24) cache-cold random DRAM reads across
        // the ~200 GB table, so parallelizing down to B=1 decode/spec-verify (total_work >= 2)
        // with 1-token task granularity slashes small-batch gather latency.
        const MIN_PARALLEL_WORK: usize = 2;
        const MIN_TOKENS_PER_TASK: usize = 1;

        if threads <= 1 || total_work < MIN_PARALLEL_WORK {
            for layer_idx in 0..num_layers {
                run_slice(layer_idx, 0, num_tokens);
            }
        } else {
            let max_chunks_per_layer = (num_tokens / MIN_TOKENS_PER_TASK).max(1);
            let chunks_per_layer = threads.div_ceil(num_layers).min(max_chunks_per_layer);
            let chunk_toks = num_tokens.div_ceil(chunks_per_layer);
            let mut slices: Vec<(usize, usize, usize)> =
                Vec::with_capacity(num_layers * chunks_per_layer);
            for layer_idx in 0..num_layers {
                let mut t_off = 0usize;
                while t_off < num_tokens {
                    let t_end = (t_off + chunk_toks).min(num_tokens);
                    slices.push((layer_idx, t_off, t_end));
                    t_off = t_end;
                }
            }
            self.pool.execute(slices.len(), |idx| {
                let (layer_idx, t_start, t_end) = slices[idx];
                run_slice(layer_idx, t_start, t_end);
            });
        }

        Ok((total_rows_bytes, num_tokens))
    }
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
}

type ShardEntryMap = HashMap<String, (std::path::PathBuf, usize, [usize; 2])>;

struct ResolvedLayerSpec {
    layer_id: u32,
    num_embeddings: usize,
    w_path: std::path::PathBuf,
    w_file_off: usize,
    expected_w: usize,
    s_path: std::path::PathBuf,
    s_file_off: usize,
    expected_s: usize,
}

fn index_engram_shards(model_dir: &Path) -> io::Result<ShardEntryMap> {
    #[derive(Deserialize)]
    struct TensorMeta {
        data_offsets: [usize; 2],
    }
    #[derive(Deserialize)]
    struct IndexFile {
        weight_map: HashMap<String, String>,
    }

    // Fast path: when `model.safetensors.index.json` exists, only open shards that hold
    // `.engram.embed.` tensors instead of parsing headers of all 48+ checkpoint shards.
    let mut candidate_paths: Vec<std::path::PathBuf> = Vec::new();
    let index_path = model_dir.join("model.safetensors.index.json");
    if let Ok(raw) = std::fs::read(&index_path)
        && let Ok(parsed) = serde_json::from_slice::<IndexFile>(&raw)
    {
        let mut seen = std::collections::HashSet::new();
        for (k, filename) in parsed.weight_map {
            if k.contains(".engram.embed.") && seen.insert(filename.clone()) {
                let p = model_dir.join(filename);
                if p.is_file() {
                    candidate_paths.push(p);
                }
            }
        }
    }
    if candidate_paths.is_empty() {
        for entry in std::fs::read_dir(model_dir)? {
            let path = entry?.path();
            if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                candidate_paths.push(path);
            }
        }
    }
    candidate_paths.sort();

    let mut shard_entries: ShardEntryMap = HashMap::new();
    for path in candidate_paths {
        let mut f = File::open(&path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hdr_len = u64::from_le_bytes(len_buf);
        let file_len = f.metadata()?.len();
        // Safetensors headers are limited to 100 MB.
        if hdr_len > 100_000_000 || hdr_len > file_len.saturating_sub(8) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid safetensors header length for {}", path.display()),
            ));
        }
        let hdr_len = hdr_len as usize;
        let mut hdr_bytes = vec![0u8; hdr_len];
        f.read_exact(&mut hdr_bytes)?;
        let data_start = 8 + hdr_len;
        let parsed: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        for (k, v) in parsed {
            if k == "__metadata__" || !k.contains(".engram.embed.") {
                continue;
            }
            let meta = serde_json::from_value::<TensorMeta>(v)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
            let [start, end] = meta.data_offsets;
            if start > end || end as u64 > file_len - data_start as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid tensor range for {k} in {}", path.display()),
                ));
            }
            if shard_entries
                .insert(k.clone(), (path.clone(), data_start, meta.data_offsets))
                .is_some()
            {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("duplicate Engram tensor {k}"),
                ));
            }
        }
    }
    Ok(shard_entries)
}

fn resolve_layer_specs(
    hasher: &EngramHasher,
    shard_entries: &ShardEntryMap,
    head_dim: usize,
) -> io::Result<Vec<ResolvedLayerSpec>> {
    let mut specs = Vec::with_capacity(hasher.layer_ids.len());
    for (&lid, &num_emb) in hasher.layer_ids.iter().zip(&hasher.num_embeddings) {
        let w_key = format!("layers.{lid}.engram.embed.weight");
        let w_key_model = format!("model.{w_key}");
        let s_key = format!("layers.{lid}.engram.embed.scale");
        let s_key_model = format!("model.{s_key}");
        let (w_path, w_base, w_off) = shard_entries
            .get(&w_key)
            .or_else(|| shard_entries.get(&w_key_model))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("missing tensor {w_key} or {w_key_model}"),
                )
            })?;
        let (s_path, s_base, s_off) = shard_entries
            .get(&s_key)
            .or_else(|| shard_entries.get(&s_key_model))
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("missing tensor {s_key} or {s_key_model}"),
                )
            })?;
        let expected_w = num_emb.checked_mul(head_dim).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "Engram table size overflow")
        })?;
        let expected_s = expected_w / 32;
        if w_off[1] - w_off[0] != expected_w {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{w_key} byte len mismatch"),
            ));
        }
        if s_off[1] - s_off[0] != expected_s {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{s_key} byte len mismatch"),
            ));
        }
        specs.push(ResolvedLayerSpec {
            layer_id: lid,
            num_embeddings: num_emb,
            w_path: w_path.clone(),
            w_file_off: w_base + w_off[0],
            expected_w,
            s_path: s_path.clone(),
            s_file_off: s_base + s_off[0],
            expected_s,
        });
    }
    Ok(specs)
}

fn create_record272_memfd(total_bytes: usize) -> io::Result<File> {
    // SAFETY: valid NUL-terminated name and flags for memfd_create.
    let raw_fd = unsafe {
        libc::memfd_create(
            c"keel-engram-rec272".as_ptr(),
            libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
        )
    };
    if raw_fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw_fd` is a newly created valid fd.
    let fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };
    if unsafe { libc::ftruncate(fd.as_raw_fd(), total_bytes as libc::off_t) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(File::from(fd))
}

fn seal_and_map_record272(file: File, total_bytes: usize) -> io::Result<(OwnedFd, TableBacking)> {
    let fd: OwnedFd = file.into();
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_ADD_SEALS, RECORD272_RO_SEALS) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: read-only shared mapping of sealed `memfd` of exact size `total_bytes`.
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total_bytes,
            libc::PROT_READ,
            libc::MAP_SHARED,
            fd.as_raw_fd(),
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    if total_bytes >= (2 << 20) {
        // SAFETY: `raw` is a valid mapping of `total_bytes` bytes.
        unsafe {
            let _ = libc::madvise(raw, total_bytes, libc::MADV_HUGEPAGE);
        }
    }
    let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
    Ok((
        fd,
        TableBacking::Mmap {
            ptr,
            len: total_bytes,
        },
    ))
}

fn build_synthetic_record272_layer(layer_id: u32, num_embeddings: usize) -> io::Result<LayerTable> {
    use std::os::unix::fs::FileExt;

    const PAGES_PER_CHUNK: usize = 4096;
    const ROWS_PER_CHUNK: usize = ENGRAM_RECORDS_PER_PAGE * PAGES_PER_CHUNK;

    let total_bytes = packed_record272_bytes(num_embeddings).max(ENGRAM_PAGE_BYTES);
    let file = create_record272_memfd(total_bytes)?;
    if num_embeddings > 0 {
        let _ = record272_fast_path_lut();
        let chunk_rows = num_embeddings.min(ROWS_PER_CHUNK);
        let mut w_buf = vec![0u8; chunk_rows * 256];
        let s_buf = vec![127u8; chunk_rows * 8];
        let mut out_buf = vec![0u8; packed_record272_bytes(chunk_rows)];
        let mut start = 0usize;
        while start < num_embeddings {
            let end = (start + ROWS_PER_CHUNK).min(num_embeddings);
            let n_rows = end - start;
            for local_row in 0..n_rows {
                let row = start + local_row;
                let base = local_row * 256;
                for c in 0..256 {
                    // Valid positive FP8 E4M3FN encodings in [0.25 .. 1.875] (0x28..0x3f).
                    w_buf[base + c] = 0x28 + (((row + c + layer_id as usize) % 24) as u8);
                }
            }
            let n_bytes = packed_record272_bytes(n_rows);
            pack_record272_slices(
                &w_buf[..n_rows * 256],
                &s_buf[..n_rows * 8],
                &mut out_buf[..n_bytes],
                n_rows,
            );
            let byte_off = ((start / ENGRAM_RECORDS_PER_PAGE) * ENGRAM_PAGE_BYTES) as u64;
            file.write_all_at(&out_buf[..n_bytes], byte_off)?;
            start = end;
        }
    }
    let (fd, backing) = seal_and_map_record272(file, total_bytes)?;
    Ok(LayerTable {
        layer_id,
        num_embeddings,
        head_dim: 256,
        scale_cols: 8,
        storage: LayerStorage::Record272 { fd, backing },
    })
}

/// Streams safetensors shards in parallel directly through the AVX2 `Record272` packer into
/// one sealed read-only `memfd` per layer (zero raw SoA copy, zero peak RAM duplication).
fn load_layers_record272_streaming(
    specs: &[ResolvedLayerSpec],
    num_threads: usize,
) -> io::Result<Vec<LayerTable>> {
    use std::os::unix::fs::FileExt;
    use std::sync::mpsc;

    struct StreamChunk {
        layer_idx: usize,
        w_fidx: usize,
        w_file_off: u64,
        s_fidx: usize,
        s_file_off: u64,
        start_row: usize,
        end_row: usize,
    }

    const PAGES_PER_CHUNK: usize = 4096; // 16 MiB packed Record272 = 15 MiB weights + 480 KiB scales

    let mut files: Vec<File> = Vec::new();
    let mut file_lens: Vec<u64> = Vec::new();
    let mut path_to_idx: HashMap<std::path::PathBuf, usize> = HashMap::new();

    let mut open_and_check = |path: &Path, offset: usize, len: usize| -> io::Result<usize> {
        let idx = if let Some(&existing) = path_to_idx.get(path) {
            existing
        } else {
            let f = File::open(path)?;
            let flen = f.metadata()?.len();
            let idx = files.len();
            files.push(f);
            file_lens.push(flen);
            path_to_idx.insert(path.to_path_buf(), idx);
            idx
        };
        let end = (offset as u64).checked_add(len as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "resident read range overflow")
        })?;
        if end > file_lens[idx] {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("resident read [{offset}..{end}) exceeds {}", path.display()),
            ));
        }
        Ok(idx)
    };

    let mut layer_fidxs: Vec<(usize, usize)> = Vec::with_capacity(specs.len());
    let mut memfd_files: Vec<(File, usize)> = Vec::with_capacity(specs.len());
    let mut max_rows = 0usize;
    let mut total_packed_bytes = 0usize;

    for spec in specs {
        let w_fidx = open_and_check(&spec.w_path, spec.w_file_off, spec.expected_w)?;
        let s_fidx = open_and_check(&spec.s_path, spec.s_file_off, spec.expected_s)?;
        layer_fidxs.push((w_fidx, s_fidx));
        let total_bytes = packed_record272_bytes(spec.num_embeddings).max(ENGRAM_PAGE_BYTES);
        let memfd_file = create_record272_memfd(total_bytes)?;
        memfd_files.push((memfd_file, total_bytes));
        max_rows = max_rows.max(spec.num_embeddings);
        total_packed_bytes = total_packed_bytes.saturating_add(total_bytes);
    }

    let chunk_pages = max_rows
        .div_ceil(ENGRAM_RECORDS_PER_PAGE)
        .clamp(1, PAGES_PER_CHUNK);
    let rows_per_chunk = chunk_pages * ENGRAM_RECORDS_PER_PAGE;
    let max_chunks_per_layer = max_rows.div_ceil(rows_per_chunk);

    // Interleave chunks round-robin across layers so every layer's dedicated `pwrite` writer
    // stays saturated concurrently from the start.
    let mut chunks: Vec<StreamChunk> = Vec::new();
    for cidx in 0..max_chunks_per_layer {
        let start_row = cidx * rows_per_chunk;
        for (layer_idx, spec) in specs.iter().enumerate() {
            if start_row >= spec.num_embeddings {
                continue;
            }
            let end_row = (start_row + rows_per_chunk).min(spec.num_embeddings);
            let (w_fidx, s_fidx) = layer_fidxs[layer_idx];
            chunks.push(StreamChunk {
                layer_idx,
                w_fidx,
                w_file_off: spec.w_file_off as u64,
                s_fidx,
                s_file_off: spec.s_file_off as u64,
                start_row,
                end_row,
            });
        }
    }

    if !chunks.is_empty() {
        let _ = record272_fast_path_lut();

        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(num_threads.max(1));
        let default_io = if total_packed_bytes >= (256 << 20) {
            num_threads.max(32).min(avail)
        } else {
            num_threads.max(1).min(avail)
        };
        let io_threads = env_usize("KEEL_ENGRAM_IO_THREADS")
            .unwrap_or(default_io)
            .clamp(1, chunks.len());

        let chunk_out_bytes = chunk_pages * ENGRAM_PAGE_BYTES;
        let chunk_w_bytes = rows_per_chunk * 256;
        let chunk_s_bytes = rows_per_chunk * 8;
        let pool_bufs = (io_threads + specs.len() * 4).min(chunks.len()).max(1);

        let (rec_tx, rec_rx) = mpsc::sync_channel::<Vec<u8>>(pool_bufs);
        for _ in 0..pool_bufs {
            let _ = rec_tx.send(vec![0u8; chunk_out_bytes]);
        }
        let rec_rx = Mutex::new(rec_rx);

        let mut layer_txs = Vec::with_capacity(specs.len());
        let mut layer_rxs = Vec::with_capacity(specs.len());
        for _ in 0..specs.len() {
            let (tx, rx) = mpsc::sync_channel::<(u64, Vec<u8>, usize)>(pool_bufs);
            layer_txs.push(tx);
            layer_rxs.push(rx);
        }

        let next_idx = AtomicUsize::new(0);
        let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
        let failed = AtomicBool::new(false);
        let next_idx_ref = &next_idx;
        let files_ref = &files;
        let chunks_ref = &chunks;
        let err_ref = &first_err;
        let failed_ref = &failed;
        let rec_rx_ref = &rec_rx;
        let rec_tx_ref = &rec_tx;

        let record_err = |e: io::Error| {
            failed_ref.store(true, Ordering::Release);
            let mut slot = err_ref.lock().unwrap_or_else(|g| g.into_inner());
            if slot.is_none() {
                *slot = Some(e);
            }
        };

        thread::scope(|s| {
            // Spawn one dedicated `pwrite` writer per layer memfd (Linux shmem takes
            // `inode_lock` exclusively on pwrite, so 1 writer per memfd achieves peak
            // throughput with zero lock contention).
            for ((file, _), rx) in memfd_files.iter().zip(layer_rxs) {
                s.spawn(move || {
                    for (byte_off, buf, n_bytes) in rx {
                        if !failed_ref.load(Ordering::Acquire)
                            && let Err(e) = file.write_all_at(&buf[..n_bytes], byte_off)
                        {
                            record_err(e);
                        }
                        let _ = rec_tx_ref.try_send(buf);
                    }
                });
            }

            // Spawn `io_threads` parallel reader+packer workers streaming GPFS `pread`
            // chunks directly through in-cache AVX2 `Record272` packing.
            for _ in 0..io_threads {
                let txs = layer_txs.clone();
                s.spawn(move || {
                    let mut w_buf = vec![0u8; chunk_w_bytes];
                    let mut s_buf = vec![0u8; chunk_s_bytes];
                    loop {
                        if failed_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = next_idx_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= chunks_ref.len() {
                            break;
                        }
                        let c = &chunks_ref[idx];
                        let n_rows = c.end_row - c.start_row;
                        let w_len = n_rows * 256;
                        let s_len = n_rows * 8;
                        let w_off = c.w_file_off + (c.start_row as u64) * 256;
                        let s_off = c.s_file_off + (c.start_row as u64) * 8;
                        if let Err(e) =
                            files_ref[c.w_fidx].read_exact_at(&mut w_buf[..w_len], w_off)
                        {
                            record_err(e);
                            break;
                        }
                        if let Err(e) =
                            files_ref[c.s_fidx].read_exact_at(&mut s_buf[..s_len], s_off)
                        {
                            record_err(e);
                            break;
                        }
                        if failed_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let Ok(mut out_buf) = ({
                            let guard = rec_rx_ref.lock().unwrap_or_else(|g| g.into_inner());
                            guard.recv()
                        }) else {
                            break;
                        };
                        let n_bytes = packed_record272_bytes(n_rows);
                        pack_record272_slices(
                            &w_buf[..w_len],
                            &s_buf[..s_len],
                            &mut out_buf[..n_bytes],
                            n_rows,
                        );
                        let byte_off =
                            ((c.start_row / ENGRAM_RECORDS_PER_PAGE) * ENGRAM_PAGE_BYTES) as u64;
                        if txs[c.layer_idx].send((byte_off, out_buf, n_bytes)).is_err() {
                            break;
                        }
                    }
                });
            }
            // Drop the main thread's sender handles so each writer's channel closes cleanly
            // as soon as all reader+packer workers finish.
            drop(layer_txs);
        });

        if let Some(err) = first_err.into_inner().unwrap_or_else(|g| g.into_inner()) {
            return Err(err);
        }
    }

    let mut layers = Vec::with_capacity(specs.len());
    for (spec, (file, total_bytes)) in specs.iter().zip(memfd_files) {
        let (fd, backing) = seal_and_map_record272(file, total_bytes)?;
        layers.push(LayerTable {
            layer_id: spec.layer_id,
            num_embeddings: spec.num_embeddings,
            head_dim: 256,
            scale_cols: 8,
            storage: LayerStorage::Record272 { fd, backing },
        });
    }
    Ok(layers)
}

fn alloc_anon_rw(len: usize) -> io::Result<(TableBacking, *mut u8)> {
    if len == 0 {
        return Ok((TableBacking::Owned(Vec::new()), std::ptr::null_mut()));
    }
    // Anonymous private mmap avoids single-threaded upfront zero-fill; pages fault in
    // parallel directly on pread write, with 2 MiB THP enabled when >= 2 MiB.
    // SAFETY: MAP_PRIVATE | MAP_ANONYMOUS with valid non-zero `len`.
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    if len >= (2 << 20) {
        // SAFETY: `raw` is a valid mapping of `len` bytes.
        unsafe {
            let _ = libc::madvise(raw, len, libc::MADV_HUGEPAGE);
        }
    }
    let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
    Ok((TableBacking::Mmap { ptr, len }, ptr.as_ptr()))
}

fn read_layers_resident_parallel_split(
    specs: &[ResolvedLayerSpec],
    head_dim: usize,
    scale_cols: usize,
    num_threads: usize,
) -> io::Result<Vec<LayerTable>> {
    use std::os::unix::fs::FileExt;

    struct ReadChunk {
        file_idx: usize,
        file_off: u64,
        dst: SharedMutPtr,
        len: usize,
    }

    const CHUNK_BYTES: usize = 16 << 20;
    let mut files: Vec<File> = Vec::new();
    let mut file_lens: Vec<u64> = Vec::new();
    let mut path_to_idx: HashMap<std::path::PathBuf, usize> = HashMap::new();
    let mut chunks: Vec<ReadChunk> = Vec::new();
    let mut layers: Vec<LayerTable> = Vec::with_capacity(specs.len());
    let mut total_bytes: usize = 0;

    let mut open_and_check = |path: &Path, offset: usize, len: usize| -> io::Result<usize> {
        let idx = if let Some(&existing) = path_to_idx.get(path) {
            existing
        } else {
            let f = File::open(path)?;
            let flen = f.metadata()?.len();
            let idx = files.len();
            files.push(f);
            file_lens.push(flen);
            path_to_idx.insert(path.to_path_buf(), idx);
            idx
        };
        let end = (offset as u64).checked_add(len as u64).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "resident read range overflow")
        })?;
        if end > file_lens[idx] {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                format!("resident read [{offset}..{end}) exceeds {}", path.display()),
            ));
        }
        Ok(idx)
    };

    for spec in specs {
        let w_fidx = open_and_check(&spec.w_path, spec.w_file_off, spec.expected_w)?;
        let s_fidx = open_and_check(&spec.s_path, spec.s_file_off, spec.expected_s)?;
        let (weight_backing, w_ptr) = alloc_anon_rw(spec.expected_w)?;
        let (scale_backing, s_ptr) = alloc_anon_rw(spec.expected_s)?;
        total_bytes = total_bytes
            .saturating_add(spec.expected_w)
            .saturating_add(spec.expected_s);

        let mut push_chunks = |file_idx: usize, base_off: usize, dst: *mut u8, len: usize| {
            let mut off = 0usize;
            while off < len {
                let clen = (len - off).min(CHUNK_BYTES);
                // SAFETY: `off + clen <= len` within the live mmap owned by `layers`.
                let ptr = unsafe { dst.add(off) };
                chunks.push(ReadChunk {
                    file_idx,
                    file_off: (base_off + off) as u64,
                    dst: SharedMutPtr(ptr),
                    len: clen,
                });
                off += clen;
            }
        };
        push_chunks(w_fidx, spec.w_file_off, w_ptr, spec.expected_w);
        push_chunks(s_fidx, spec.s_file_off, s_ptr, spec.expected_s);

        layers.push(LayerTable {
            layer_id: spec.layer_id,
            num_embeddings: spec.num_embeddings,
            head_dim,
            scale_cols,
            storage: LayerStorage::Split {
                weight_backing,
                weight_offset: 0,
                scale_backing,
                scale_offset: 0,
            },
        });
    }

    if !chunks.is_empty() {
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(num_threads.max(1));
        let default_io = if total_bytes >= (256 << 20) {
            num_threads.max(32).min(avail)
        } else {
            num_threads.max(1).min(avail)
        };
        let io_threads = env_usize("KEEL_ENGRAM_IO_THREADS")
            .unwrap_or(default_io)
            .clamp(1, chunks.len());
        let next_idx = AtomicUsize::new(0);
        let first_err: Mutex<Option<io::Error>> = Mutex::new(None);
        let failed = AtomicBool::new(false);
        let files_ref = &files;
        let chunks_ref = &chunks;
        let err_ref = &first_err;
        let failed_ref = &failed;

        thread::scope(|s| {
            for _ in 0..io_threads {
                s.spawn(|| {
                    loop {
                        if failed_ref.load(Ordering::Relaxed) {
                            break;
                        }
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= chunks_ref.len() {
                            break;
                        }
                        let c = &chunks_ref[idx];
                        // SAFETY: chunks cover strictly disjoint ranges inside live anonymous
                        // mmaps owned by `layers` for the entire duration of `thread::scope`.
                        let dst_slice = unsafe { std::slice::from_raw_parts_mut(c.dst.0, c.len) };
                        if let Err(e) = files_ref[c.file_idx].read_exact_at(dst_slice, c.file_off) {
                            failed_ref.store(true, Ordering::Relaxed);
                            let mut slot = err_ref.lock().unwrap_or_else(|g| g.into_inner());
                            if slot.is_none() {
                                *slot = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap_or_else(|g| g.into_inner()) {
            return Err(err);
        }
    }

    // Seal anonymous resident buffers read-only after loading completes.
    for layer in &layers {
        if let LayerStorage::Split {
            weight_backing,
            scale_backing,
            ..
        } = &layer.storage
        {
            for backing in [weight_backing, scale_backing] {
                if let TableBacking::Mmap { ptr, len } = backing {
                    // SAFETY: valid mmap range owned by `layer`.
                    unsafe {
                        let _ = libc::mprotect(ptr.as_ptr().cast(), *len, libc::PROT_READ);
                    }
                }
            }
        }
    }

    Ok(layers)
}

fn mmap_readonly_file(
    path: &Path,
    byte_offset: usize,
    len: usize,
) -> io::Result<(TableBacking, usize)> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len() as usize;
    if byte_offset
        .checked_add(len)
        .is_none_or(|end| end > file_len)
    {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!(
                "mmap range [{byte_offset}..+{len}) exceeds {}",
                path.display()
            ),
        ));
    }
    // SAFETY: read-only file mmap with valid length.
    let raw = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            file_len,
            libc::PROT_READ,
            libc::MAP_SHARED,
            file.as_raw_fd(),
            0,
        )
    };
    if raw == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    // Hint transparent huge pages for reduced TLB pressure on random row lookups.
    // SAFETY: `raw` is a valid mapping of `file_len` bytes.
    unsafe {
        let _ = libc::madvise(raw, file_len, libc::MADV_HUGEPAGE);
    }
    let ptr = NonNull::new(raw.cast::<u8>()).ok_or_else(io::Error::last_os_error)?;
    Ok((TableBacking::Mmap { ptr, len: file_len }, byte_offset))
}

fn fp8_e4m3_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; 256];
        for b in 0..256u32 {
            let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
            let exp = (b >> 3) & 0x0f;
            let mant = b & 0x07;
            t[b as usize] = if exp == 0 {
                sign * (mant as f32 / 8.0) * 2.0f32.powi(-6)
            } else if exp == 15 && mant == 7 {
                0.0
            } else {
                sign * (1.0 + mant as f32 / 8.0) * 2.0f32.powi(exp as i32 - 7)
            };
        }
        t
    })
}

#[inline]
fn f32_to_bf16_le(v: f32) -> [u8; 2] {
    let bits = v.to_bits();
    // Round-to-nearest-even to match hardware BF16 conversion.
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    ((rounded >> 16) as u16).to_le_bytes()
}

#[inline]
fn dequant_fp8_e8m0_to_bf16(weights: &[u8], scales: &[u8], out_bf16: &mut [u8]) {
    let lut = fp8_e4m3_lut();
    for (blk, &s_byte) in scales.iter().enumerate() {
        let scale = if s_byte == 0 || s_byte == 0xff {
            0.0f32
        } else {
            f32::from_bits((s_byte as u32) << 23)
        };
        let w_blk = &weights[blk * 32..(blk + 1) * 32];
        let o_blk = &mut out_bf16[blk * 64..(blk + 1) * 64];
        for i in 0..32 {
            let bf = f32_to_bf16_le(lut[w_blk[i] as usize] * scale);
            o_blk[i * 2] = bf[0];
            o_blk[i * 2 + 1] = bf[1];
        }
    }
}

#[inline]
fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else if e == 255 {
        f32::from_bits(0x7fc0_0000)
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

#[inline]
fn e4m3_to_f32(c: u8) -> f32 {
    let s = c >> 7;
    let e = (c >> 3) & 0x0f;
    let m = c & 0x07;
    if e == 15 && m == 7 {
        return f32::from_bits(0x7fc0_0000);
    }
    let v = if e == 0 {
        (m as f32) * (1.0f32 / 512.0f32)
    } else {
        f32::from_bits((((e as u32) + 120) << 23) | ((m as u32) << 20))
    };
    if s != 0 { -v } else { v }
}

#[inline]
fn e4m3_from_f32(x: f32) -> u8 {
    let sign = if (x.to_bits() >> 31) != 0 {
        0x80u8
    } else {
        0u8
    };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    let mut e = (((a.to_bits() >> 23) & 0xff) as i32) - 127;
    if e < -6 {
        e = -6;
    }
    let q = a * f32::from_bits(((127 + 3 - e) as u32) << 23);
    let mut m = q.round_ties_even() as i32;
    if m >= 16 {
        m = 8;
        e += 1;
    }
    let mut code = if m < 8 {
        m as u32
    } else {
        (((e + 7) as u32) << 3) | ((m - 8) as u32)
    };
    if code > 0x7e {
        code = 0x7e;
    }
    (code as u8) | sign
}

#[inline]
fn bf16_roundtrip_f32(f: f32) -> f32 {
    let mut b = f.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return f32::from_bits(((b >> 16) | 0x40) << 16);
    }
    b = b.wrapping_add(0x7fff + ((b >> 16) & 1));
    f32::from_bits(b & 0xffff_0000)
}

#[inline]
fn act_scale_exponent(amax: f32) -> i32 {
    let clamped = if amax > 1e-4f32 { amax } else { 1e-4f32 };
    let t = clamped * (1.0f32 / 448.0f32);
    let bits = t.to_bits();
    (((bits >> 23) & 0xff) as i32) - 127 + i32::from((bits & 0x007f_ffff) != 0)
}

fn record272_fast_path_lut() -> &'static [u8; 256 * 128] {
    static LUT: OnceLock<[u8; 256 * 128]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut table = [0u8; 256 * 128];
        for s_byte in 0..256usize {
            let k = (s_byte as i32) - 127;
            if !(-117..=120).contains(&k) {
                continue;
            }
            let s = e8m0_to_f32(s_byte as u8);
            for cmax in 0..127usize {
                if act_scale_exponent(e4m3_to_f32(cmax as u8) * s) == k {
                    table[(s_byte << 7) | cmax] = 1;
                }
            }
        }
        table
    })
}

#[inline]
fn pack_record272_slow_group(c: &[u8], s_byte: u8, dst_group: &mut [u8]) -> u8 {
    let s = e8m0_to_f32(s_byte);
    let mut vals = [0.0f32; 32];
    let mut amax = 0.0f32;
    for j in 0..32 {
        let v = bf16_roundtrip_f32(e4m3_to_f32(c[j]) * s);
        vals[j] = v;
        let abs_v = v.abs();
        if abs_v > amax {
            amax = abs_v;
        }
    }
    let ea = act_scale_exponent(amax);
    let inv = f32::from_bits(((127 - ea) as u32) << 23);
    for j in 0..32 {
        let q = (vals[j] * inv).clamp(-448.0f32, 448.0f32);
        dst_group[j] = e4m3_from_f32(q);
    }
    (ea + 127) as u8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_record272_row_avx2(
    weights: &[u8],
    scales: &[u8],
    record: &mut [u8; ENGRAM_RECORD272_BYTES],
    lut: &[u8; 256 * 128],
) {
    use std::arch::x86_64::*;
    let mask = _mm256_set1_epi8(0x7f);
    let w_base = weights.as_ptr();
    let r_base = record.as_mut_ptr();
    for g in 0..8usize {
        let off = g * 32;
        let v = unsafe { _mm256_loadu_si256(w_base.add(off).cast::<__m256i>()) };
        let mag = _mm256_and_si256(v, mask);
        let hi = _mm256_extracti128_si256::<1>(mag);
        let lo = _mm256_castsi256_si128(mag);
        let m16 = _mm_max_epu8(lo, hi);
        let m8 = _mm_max_epu8(m16, _mm_srli_si128::<8>(m16));
        let m4 = _mm_max_epu8(m8, _mm_srli_si128::<4>(m8));
        let m2 = _mm_max_epu8(m4, _mm_srli_si128::<2>(m4));
        let m1 = _mm_max_epu8(m2, _mm_srli_si128::<1>(m2));
        let cmax = (_mm_cvtsi128_si32(m1) & 0x7f) as usize;
        let s_byte = scales[g];
        if lut[((s_byte as usize) << 7) | cmax] != 0 {
            unsafe {
                _mm256_storeu_si256(r_base.add(off).cast::<__m256i>(), v);
            }
            record[256 + g] = s_byte;
        } else {
            record[256 + g] = pack_record272_slow_group(
                &weights[off..off + 32],
                s_byte,
                &mut record[off..off + 32],
            );
        }
    }
    record[264..272].fill(0);
}

fn pack_record272_slices(weights: &[u8], scales: &[u8], dst_buf: &mut [u8], n_rows: usize) {
    debug_assert_eq!(weights.len(), n_rows * 256);
    debug_assert_eq!(scales.len(), n_rows * 8);
    debug_assert!(dst_buf.len() >= packed_record272_bytes(n_rows));
    // Zero the trailing partial page (if any) when `n_rows` is not a multiple of 15.
    let rem = n_rows % ENGRAM_RECORDS_PER_PAGE;
    if rem != 0 {
        let last_page_start = (n_rows / ENGRAM_RECORDS_PER_PAGE) * ENGRAM_PAGE_BYTES;
        let tail_start = last_page_start + rem * ENGRAM_RECORD272_BYTES;
        dst_buf[tail_start..last_page_start + ENGRAM_PAGE_BYTES].fill(0);
    }
    let lut = record272_fast_path_lut();
    let base_ptr = dst_buf.as_mut_ptr();
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above; `dst_buf` has capacity for all packed rows.
        unsafe {
            pack_record272_slices_avx2(weights, scales, base_ptr, n_rows, lut);
        }
        return;
    }
    let mut page_off = 0usize;
    let mut slot = 0usize;
    for local_row in 0..n_rows {
        let off = page_off + slot * ENGRAM_RECORD272_BYTES;
        // SAFETY: `off + 272 <= dst_buf.len()`.
        let dst = unsafe { &mut *base_ptr.add(off).cast::<[u8; ENGRAM_RECORD272_BYTES]>() };
        pack_record272_row(
            &weights[local_row * 256..(local_row + 1) * 256],
            &scales[local_row * 8..(local_row + 1) * 8],
            dst,
        );
        slot += 1;
        if slot == ENGRAM_RECORDS_PER_PAGE {
            // Zero the 16-byte page trailer `[4080..4096)`.
            dst_buf[page_off + 4080..page_off + ENGRAM_PAGE_BYTES].fill(0);
            slot = 0;
            page_off += ENGRAM_PAGE_BYTES;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_record272_slices_avx2(
    weights: &[u8],
    scales: &[u8],
    base_ptr: *mut u8,
    n_rows: usize,
    lut: &[u8; 256 * 128],
) {
    let mut page_off = 0usize;
    let mut slot = 0usize;
    for local_row in 0..n_rows {
        let off = page_off + slot * ENGRAM_RECORD272_BYTES;
        let w_start = local_row * 256;
        let s_start = local_row * 8;
        let dst = unsafe { &mut *base_ptr.add(off).cast::<[u8; ENGRAM_RECORD272_BYTES]>() };
        unsafe {
            pack_record272_row_avx2(
                &weights[w_start..w_start + 256],
                &scales[s_start..s_start + 8],
                dst,
                lut,
            );
        }
        slot += 1;
        if slot == ENGRAM_RECORDS_PER_PAGE {
            // Zero the 16-byte page trailer `[4080..4096)`.
            unsafe {
                std::ptr::write_bytes(base_ptr.add(page_off + 4080), 0, 16);
            }
            slot = 0;
            page_off += ENGRAM_PAGE_BYTES;
        }
    }
}

/// Packs one `[256]` FP8 E4M3 weight row + `[8]` UE8M0 scale row into the exact
/// 272-byte record (`act_quant(bf16(dequant(row)))` + 8-byte zero pad).
pub fn pack_record272_row(
    weights: &[u8],
    scales: &[u8],
    record: &mut [u8; ENGRAM_RECORD272_BYTES],
) {
    debug_assert_eq!(weights.len(), 256);
    debug_assert_eq!(scales.len(), 8);
    let lut = record272_fast_path_lut();
    for g in 0..8 {
        let c = &weights[g * 32..(g + 1) * 32];
        let s_byte = scales[g];
        let mut cmax = 0u8;
        for &b in c {
            let mag = b & 0x7f;
            if mag > cmax {
                cmax = mag;
            }
        }
        if lut[((s_byte as usize) << 7) | (cmax as usize)] != 0 {
            record[g * 32..(g + 1) * 32].copy_from_slice(c);
            record[256 + g] = s_byte;
            continue;
        }
        record[256 + g] = pack_record272_slow_group(c, s_byte, &mut record[g * 32..(g + 1) * 32]);
    }
    record[264..272].fill(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record272_lut_and_simd_match_scalar_reference() {
        let mut weights = [0u8; 256];
        let mut scales = [0u8; 8];
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u8 = || -> u8 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 24) as u8
        };
        let edge_scales = [0u8, 1, 9, 10, 11, 120, 127, 246, 247, 248, 254, 255];
        let lut = record272_fast_path_lut();

        for iter in 0..2048usize {
            for b in &mut weights {
                *b = next_u8();
            }
            if iter % 4 == 0 {
                // Inject NaN / extreme magnitudes.
                weights[iter % 256] = if iter % 8 == 0 { 0x7f } else { 0xff };
            }
            for (g, s) in scales.iter_mut().enumerate() {
                *s = if iter < 256 {
                    edge_scales[(iter + g) % edge_scales.len()]
                } else {
                    next_u8()
                };
            }
            // Reference without LUT: compute slow path directly and compare against fast path.
            let mut expected = [0u8; ENGRAM_RECORD272_BYTES];
            for g in 0..8 {
                let c = &weights[g * 32..(g + 1) * 32];
                let s_byte = scales[g];
                let k = (s_byte as i32) - 127;
                let mut cmax = 0u8;
                for &b in c {
                    cmax = cmax.max(b & 0x7f);
                }
                if (-117..=120).contains(&k)
                    && cmax < 0x7f
                    && act_scale_exponent(e4m3_to_f32(cmax) * e8m0_to_f32(s_byte)) == k
                {
                    expected[g * 32..(g + 1) * 32].copy_from_slice(c);
                    expected[256 + g] = s_byte;
                } else {
                    expected[256 + g] =
                        pack_record272_slow_group(c, s_byte, &mut expected[g * 32..(g + 1) * 32]);
                }
            }
            expected[264..272].fill(0);

            let mut scalar_out = [0xaa; ENGRAM_RECORD272_BYTES];
            pack_record272_row(&weights, &scales, &mut scalar_out);
            assert_eq!(scalar_out, expected, "scalar LUT mismatch at iter {iter}");

            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                let mut avx2_out = [0x55; ENGRAM_RECORD272_BYTES];
                // SAFETY: AVX2 availability verified above.
                unsafe {
                    pack_record272_row_avx2(&weights, &scales, &mut avx2_out, lut);
                }
                assert_eq!(avx2_out, expected, "avx2 mismatch at iter {iter}");
            }
        }
    }

    #[test]
    fn single_copy_record272_streaming_gather_matches_exported_shm_byte_for_byte() {
        use std::io::Write;
        use std::os::unix::fs::MetadataExt;

        use super::super::hash::EngramLayoutConfig;

        let head_dim = 256usize;
        let scale_cols = 8usize;
        let layer_ids = vec![1u32, 14u32];
        // Non-multiples of 15 (records/page) so partial last pages + page trailers are exercised.
        let num_embeddings = vec![2048usize, 2063usize];

        let dir = std::env::temp_dir().join(format!(
            "keel-engram-rec272-single-copy-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let mut raw_weights: Vec<Vec<u8>> = Vec::new();
        let mut raw_scales: Vec<Vec<u8>> = Vec::new();
        let mut weight_map = serde_json::Map::new();

        for (l_idx, (&lid, &num_emb)) in layer_ids.iter().zip(&num_embeddings).enumerate() {
            let mut w = vec![0u8; num_emb * head_dim];
            let mut s = vec![0u8; num_emb * scale_cols];
            for row in 0..num_emb {
                let w_off = row * head_dim;
                let s_off = row * scale_cols;
                for g in 0..scale_cols {
                    // Mix fast-path saturated rows (`0x76` = 224.0 -> cmax near 448) and
                    // slow-path edge-case rows (`0x30` = 0.5, scale=127, or all-zero).
                    let is_edge = (row + g + l_idx) % 7 == 0;
                    s[s_off + g] = if is_edge {
                        127
                    } else {
                        120 + ((row + g) % 10) as u8
                    };
                    for j in 0..32 {
                        w[w_off + g * 32 + j] = if is_edge {
                            if row % 14 == 0 {
                                0
                            } else {
                                0x28 + (((row + j) % 16) as u8)
                            }
                        } else if j == 0 {
                            0x7b // 352.0 -> triggers fast path
                        } else {
                            0x20 + (((row + g * 32 + j + l_idx) % 80) as u8)
                        };
                    }
                }
            }
            let shard_name = format!("model-{:05}-of-00002.safetensors", l_idx + 1);
            let w_key = format!("layers.{lid}.engram.embed.weight");
            let s_key = format!("layers.{lid}.engram.embed.scale");
            weight_map.insert(w_key.clone(), serde_json::Value::String(shard_name.clone()));
            weight_map.insert(s_key.clone(), serde_json::Value::String(shard_name.clone()));

            let header = serde_json::json!({
                w_key: {
                    "dtype": "F8_E4M3",
                    "shape": [num_emb, head_dim],
                    "data_offsets": [0, w.len()],
                },
                s_key: {
                    "dtype": "U8",
                    "shape": [num_emb, scale_cols],
                    "data_offsets": [w.len(), w.len() + s.len()],
                }
            });
            let hdr_bytes = serde_json::to_vec(&header).expect("serialize header");
            let mut file = File::create(dir.join(&shard_name)).expect("create shard");
            file.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
                .expect("write hdr len");
            file.write_all(&hdr_bytes).expect("write hdr");
            file.write_all(&w).expect("write weights");
            file.write_all(&s).expect("write scales");
            file.flush().expect("flush shard");

            raw_weights.push(w);
            raw_scales.push(s);
        }
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap(),
        )
        .expect("write index");

        let cfg = EngramLayoutConfig {
            layer_ids: layer_ids.clone(),
            num_embeddings: num_embeddings.clone(),
            max_ngram_size: 4,
            n_heads: 2,
            head_dim,
            engram_vocab_size: 200,
            compressed_vocab_size: 128,
            pad_token_id: 0,
            dead_token_ids: vec![129264],
            token_map: (0..256).map(|i| i % 128).collect(),
            multipliers: vec![vec![11, 23, 37, 53], vec![13, 29, 41, 59]],
        };
        let hasher = EngramHasher::from_config(cfg).expect("hasher");

        // Both default (`from_tables_for_checkpoint`) and `--resident` (`resident_for_checkpoint`)
        // load head_dim=256 checkpoints strictly into single-copy Record272 memfds.
        let store_default =
            EngramTableStore::from_tables_for_checkpoint(hasher.clone(), &dir, &dir, 4)
                .expect("default load");
        assert!(store_default.is_record272());
        drop(store_default);

        let store = EngramTableStore::resident_for_checkpoint(hasher, &dir, &dir, 4)
            .expect("resident load");
        assert!(store.is_record272());
        let expected_total_bytes: u64 = num_embeddings
            .iter()
            .map(|&n| packed_record272_bytes(n) as u64)
            .sum();
        assert_eq!(store.total_table_bytes(), expected_total_bytes);

        // Removing the source shard files must not affect resident sealed memfds.
        let _ = std::fs::remove_dir_all(&dir);

        // Export twice and verify both calls return dups of the exact same sealed memfd inode.
        let exp1 = store.export_record272_shm().expect("export 1");
        let exp2 = store.export_record272_shm().expect("export 2");
        assert_eq!(exp1.len(), 2);
        let mut mapped_layers: Vec<Vec<u8>> = Vec::new();
        for (l_idx, (e1, e2)) in exp1.iter().zip(exp2.iter()).enumerate() {
            let m1 = File::from(e1.fd.try_clone().unwrap()).metadata().unwrap();
            let m2 = File::from(e2.fd.try_clone().unwrap()).metadata().unwrap();
            assert_eq!(
                m1.ino(),
                m2.ino(),
                "export must dup the single resident memfd"
            );
            let seals = unsafe { libc::fcntl(e1.fd.as_raw_fd(), libc::F_GET_SEALS) };
            assert_eq!(seals & RECORD272_RO_SEALS, RECORD272_RO_SEALS);

            let len = e1.byte_len as usize;
            assert_eq!(len, packed_record272_bytes(num_embeddings[l_idx]));
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    e1.fd.as_raw_fd(),
                    0,
                )
            };
            assert_ne!(ptr, libc::MAP_FAILED);
            let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) }.to_vec();
            unsafe { libc::munmap(ptr, len) };

            // Verify every row matches scalar `pack_record272_row` and trailers/tails are zero.
            let n_emb = num_embeddings[l_idx];
            for row in 0..n_emb {
                let mut expected_rec = [0u8; ENGRAM_RECORD272_BYTES];
                pack_record272_row(
                    &raw_weights[l_idx][row * 256..(row + 1) * 256],
                    &raw_scales[l_idx][row * 8..(row + 1) * 8],
                    &mut expected_rec,
                );
                let off = record272_offset(row);
                assert_eq!(
                    &bytes[off..off + ENGRAM_RECORD272_BYTES],
                    &expected_rec,
                    "layer {l_idx} row {row} mismatch"
                );
                assert_eq!(
                    store.layers[l_idx].record272_row(row).unwrap(),
                    &expected_rec
                );
            }
            // Verify 16-byte trailer on full pages and zeroed tail on partial final page.
            let full_pages = n_emb / ENGRAM_RECORDS_PER_PAGE;
            for p in 0..full_pages {
                let base = p * ENGRAM_PAGE_BYTES;
                assert_eq!(&bytes[base + 4080..base + ENGRAM_PAGE_BYTES], &[0u8; 16]);
            }
            let rem = n_emb % ENGRAM_RECORDS_PER_PAGE;
            if rem != 0 {
                let tail_start = full_pages * ENGRAM_PAGE_BYTES + rem * ENGRAM_RECORD272_BYTES;
                assert!(bytes[tail_start..].iter().all(|&b| b == 0));
            }
            mapped_layers.push(bytes);
        }

        // Verify `gather_batch_into` (PackedFp8E8m0 and Bf16) matches exported Record272 SHM
        // byte-for-byte for every hashed (layer, token, col).
        let query_starts = [0u32, 4, 7];
        let positions = [0u64, 1, 2, 3, 0, 1, 2];
        let lookback = [-1i32, -1, -1, 5, 6, 7];
        let tokens = [10u32, 11, 129264, 13, 20, 21, 22];
        let num_tokens = tokens.len();
        let n_cols = store.hasher.n_hash_cols;

        let fp8_bph = EngramRowFormat::PackedFp8E8m0.bytes_per_head(head_dim);
        let mut rows_fp8 = vec![0u8; 2 * num_tokens * n_cols * fp8_bph];
        let mut mask_fp8 = vec![0u8; num_tokens];
        store
            .gather_batch_into(
                EngramRowFormat::PackedFp8E8m0,
                &query_starts,
                &positions,
                &lookback,
                &tokens,
                &mut rows_fp8,
                &mut mask_fp8,
            )
            .expect("gather fp8");
        assert_eq!(mask_fp8, vec![1, 1, 0, 1, 1, 1, 1]);

        let bf16_bph = EngramRowFormat::Bf16.bytes_per_head(head_dim);
        let mut rows_bf16 = vec![0u8; 2 * num_tokens * n_cols * bf16_bph];
        let mut mask_bf16 = vec![0u8; num_tokens];
        store
            .gather_batch_into(
                EngramRowFormat::Bf16,
                &query_starts,
                &positions,
                &lookback,
                &tokens,
                &mut rows_bf16,
                &mut mask_bf16,
            )
            .expect("gather bf16");
        assert_eq!(mask_bf16, mask_fp8);

        let mut row_ids = vec![0u32; n_cols];
        for (l_idx, layer) in mapped_layers.iter().enumerate() {
            for (r_idx, span) in query_starts.windows(2).enumerate() {
                let s = span[0] as usize;
                let e = span[1] as usize;
                let chunk_start_pos = positions[s] as i64;
                for (tok_idx, &position) in positions.iter().enumerate().take(e).skip(s) {
                    store.hasher.hash_token_layer(
                        l_idx,
                        r_idx,
                        tok_idx,
                        chunk_start_pos,
                        position as i64,
                        &tokens,
                        &lookback,
                        &mut row_ids,
                    );
                    for (col, &rid) in row_ids.iter().enumerate() {
                        let rec_off = record272_offset(rid as usize);
                        let shm_rec = &layer[rec_off..rec_off + 264];

                        let fp8_off = ((l_idx * num_tokens + tok_idx) * n_cols + col) * fp8_bph;
                        assert_eq!(
                            &rows_fp8[fp8_off..fp8_off + fp8_bph],
                            shm_rec,
                            "PackedFp8E8m0 gather mismatch at layer={l_idx} tok={tok_idx} col={col}"
                        );

                        let mut expected_bf16 = vec![0u8; bf16_bph];
                        dequant_fp8_e8m0_to_bf16(
                            &shm_rec[..256],
                            &shm_rec[256..264],
                            &mut expected_bf16,
                        );
                        let bf16_off = ((l_idx * num_tokens + tok_idx) * n_cols + col) * bf16_bph;
                        assert_eq!(
                            &rows_bf16[bf16_off..bf16_off + bf16_bph],
                            expected_bf16.as_slice(),
                            "Bf16 gather mismatch at layer={l_idx} tok={tok_idx} col={col}"
                        );
                    }
                }
            }
        }
    }
}
