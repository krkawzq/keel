//! Bit-exact N-gram hashing for the decoupled Engram Host Engine.
//!
//! Matches the reference Python implementation (`find_next_prime`,
//! `EngramLayout`, `_hash_ids_kernel`) bit-for-bit.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// Sentinel value for tokens excluded from n-grams (e.g. image placeholders).
pub const DEAD_ID: i64 = -1;

/// Configuration describing a model's Engram hash layout and token compression map.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EngramLayoutConfig {
    pub layer_ids: Vec<u32>,
    pub num_embeddings: Vec<usize>,
    pub max_ngram_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub engram_vocab_size: usize,
    pub compressed_vocab_size: usize,
    pub pad_token_id: u32,
    #[serde(default)]
    pub dead_token_ids: Vec<u32>,
    /// Maps raw vocab token_id -> compressed token id (`len >= vocab_size`).
    pub token_map: Vec<u32>,
    /// Per-layer odd hash multipliers `[num_layers][max_ngram_size]`.
    /// When omitted, deterministically generated using `default_multipliers`.
    #[serde(default)]
    pub multipliers: Vec<Vec<i64>>,
}

/// Precomputed immutable hash tables for fast multi-threaded CPU lookup.
#[derive(Debug, Clone)]
pub struct EngramHasher {
    pub layer_ids: Vec<u32>,
    pub num_embeddings: Vec<usize>,
    pub max_ngram_size: usize,
    pub n_heads: usize,
    pub n_hash_cols: usize,
    pub head_dim: usize,
    pub lookback_depth: usize,
    pub pad_compressed_id: i64,
    dead_tokens: HashSet<u32>,
    token_map: Vec<u32>,
    /// `[num_layers][max_ngram_size]`
    pub multipliers: Vec<Vec<i64>>,
    /// `[num_layers][n_hash_cols]`
    pub primes: Vec<Vec<i64>>,
    /// `[num_layers][n_hash_cols]`
    pub offsets: Vec<Vec<i64>>,
}

/// Deterministic Miller-Rabin primality test matching `engram.py::_is_prime`.
pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in SMALL {
        if n.is_multiple_of(p) {
            return n == p;
        }
    }
    let mut d = n - 1;
    let mut r = 0u32;
    while d.is_multiple_of(2) {
        d /= 2;
        r += 1;
    }
    for a in [2u64, 7, 61] {
        let mut x = mod_pow(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 0..r.saturating_sub(1) {
            x = ((x as u128 * x as u128) % n as u128) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn mod_pow(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut acc = 1u128;
    let mut b = (base as u128) % (modulus as u128);
    let m = modulus as u128;
    let _ = &mut base;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }
    acc as u64
}

pub fn find_next_prime(start: u64, seen: &HashSet<u64>) -> u64 {
    let mut candidate = start + 1;
    while !is_prime(candidate) || seen.contains(&candidate) {
        candidate += 1;
    }
    candidate
}

/// Bit-exact NumPy `SeedSequence(seed)` + `PCG64` bit generator used for
/// deterministic multiplier seeding.
struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    fn from_u64_seed(seed: u64) -> Self {
        const INIT_A: u32 = 0x43b0_d7e5;
        const MULT_A: u32 = 0x931e_8875;
        const INIT_B: u32 = 0x8b51_f9dd;
        const MULT_B: u32 = 0x58f3_8ded;
        const MIX_MULT_L: u32 = 0xca01_f9dd;
        const MIX_MULT_R: u32 = 0x4973_f715;
        const XSHIFT: u32 = 16;
        const PCG_MULT_128: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;

        let entropy: [u32; 2] = [seed as u32, (seed >> 32) as u32];
        let entropy_len = if seed > u64::from(u32::MAX) { 2 } else { 1 };

        let mut hash_const = INIT_A;
        let mut hashmix = |value: u32| -> u32 {
            let mut v = value ^ hash_const;
            hash_const = hash_const.wrapping_mul(MULT_A);
            v = v.wrapping_mul(hash_const);
            v ^ (v >> XSHIFT)
        };
        let mix = |x: u32, y: u32| -> u32 {
            let res = MIX_MULT_L
                .wrapping_mul(x)
                .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
            res ^ (res >> XSHIFT)
        };

        let mut pool = [0u32; 4];
        for (i, slot) in pool.iter_mut().enumerate() {
            let v = if i < entropy_len { entropy[i] } else { 0 };
            *slot = hashmix(v);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
                }
            }
        }

        let mut gen_const = INIT_B;
        let mut words32 = [0u32; 8];
        for (i, out) in words32.iter_mut().enumerate() {
            let mut v = pool[i % 4] ^ gen_const;
            gen_const = gen_const.wrapping_mul(MULT_B);
            v = v.wrapping_mul(gen_const);
            v ^= v >> XSHIFT;
            *out = v;
        }
        let mut words64 = [0u64; 4];
        for i in 0..4 {
            words64[i] = u64::from(words32[2 * i]) | (u64::from(words32[2 * i + 1]) << 32);
        }

        let initstate = (u128::from(words64[0]) << 64) | u128::from(words64[1]);
        let initseq = (u128::from(words64[2]) << 64) | u128::from(words64[3]);
        let inc = (initseq << 1) | 1;
        let mut state = 0u128;
        state = state.wrapping_mul(PCG_MULT_128).wrapping_add(inc);
        state = state.wrapping_add(initstate);
        state = state.wrapping_mul(PCG_MULT_128).wrapping_add(inc);
        Self { state, inc }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        const PCG_MULT_128: u128 = 0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645;
        self.state = self.state.wrapping_mul(PCG_MULT_128).wrapping_add(self.inc);
        let x = ((self.state >> 64) ^ self.state) as u64;
        let rot = (self.state >> 122) as u32;
        x.rotate_right(rot)
    }

    /// Lemire's bounded uniform integer in `[0, bound)`, matching NumPy's `Generator.integers`.
    #[inline]
    fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let rng = bound - 1;
        if rng == u64::MAX {
            return self.next_u64();
        }
        let scale = u128::from(bound);
        let mut m = u128::from(self.next_u64()) * scale;
        let mut leftover = m as u64;
        if leftover < bound {
            let threshold = bound.wrapping_neg() % bound;
            while leftover < threshold {
                m = u128::from(self.next_u64()) * scale;
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Deterministic odd hash multipliers matching the reference implementation's NumPy seeding.
pub fn default_multipliers(
    layer_ids: &[u32],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Vec<Vec<i64>> {
    let bound = ((i64::MAX / (compressed_vocab_size.max(1) as i64)) / 2).max(1) as u64;
    layer_ids
        .iter()
        .map(|&lid| {
            let mut rng = NumpyPcg64::from_u64_seed(10007u64.wrapping_mul(u64::from(lid)));
            (0..max_ngram_size)
                .map(|_| (rng.next_bounded_u64(bound) as i64) * 2 + 1)
                .collect()
        })
        .collect()
}

impl EngramHasher {
    pub fn from_config(cfg: EngramLayoutConfig) -> Result<Self, String> {
        if cfg.layer_ids.is_empty() {
            return Err("engram layer_ids must be non-empty".into());
        }
        if cfg.layer_ids.len() != cfg.num_embeddings.len() {
            return Err("layer_ids and num_embeddings lengths must match".into());
        }
        if cfg.max_ngram_size < 2 || cfg.n_heads == 0 || cfg.head_dim == 0 {
            return Err("invalid max_ngram_size / n_heads / head_dim".into());
        }
        if !cfg.head_dim.is_multiple_of(32) {
            return Err(format!(
                "head_dim {} must be a multiple of 32",
                cfg.head_dim
            ));
        }
        if (cfg.pad_token_id as usize) >= cfg.token_map.len() {
            return Err("pad_token_id out of range of token_map".into());
        }

        let n_hash_cols = (cfg.max_ngram_size - 1)
            .checked_mul(cfg.n_heads)
            .ok_or("Engram column count overflow")?;
        if [
            cfg.layer_ids.len(),
            cfg.head_dim,
            cfg.max_ngram_size,
            n_hash_cols,
        ]
        .into_iter()
        .any(|n| u16::try_from(n).is_err())
            || u32::try_from(cfg.engram_vocab_size).is_err()
            || cfg.num_embeddings.iter().any(|&n| n > u32::MAX as usize)
        {
            return Err("Engram layout exceeds wire dimensions or row ID space".into());
        }
        let mut seen = HashSet::new();
        let mut primes = Vec::with_capacity(cfg.layer_ids.len());
        let mut offsets = Vec::with_capacity(cfg.layer_ids.len());

        for &num_emb in &cfg.num_embeddings {
            let mut layer_primes = Vec::with_capacity(n_hash_cols);
            for _ in 0..(cfg.max_ngram_size - 1) {
                let mut cur = (cfg.engram_vocab_size as u64).saturating_sub(1);
                for _ in 0..cfg.n_heads {
                    cur = find_next_prime(cur, &seen);
                    seen.insert(cur);
                    layer_primes.push(cur as i64);
                }
            }
            let mut layer_offsets = Vec::with_capacity(n_hash_cols);
            let mut running = 0i64;
            for &p in &layer_primes {
                layer_offsets.push(running);
                running += p;
            }
            if (running as usize) > num_emb {
                return Err(format!(
                    "sum of prime buckets ({running}) exceeds num_embeddings ({num_emb})"
                ));
            }
            primes.push(layer_primes);
            offsets.push(layer_offsets);
        }

        let multipliers = if cfg.multipliers.is_empty() {
            default_multipliers(
                &cfg.layer_ids,
                cfg.max_ngram_size,
                cfg.compressed_vocab_size,
            )
        } else {
            if cfg.multipliers.len() != cfg.layer_ids.len()
                || cfg
                    .multipliers
                    .iter()
                    .any(|r| r.len() != cfg.max_ngram_size)
            {
                return Err("multipliers shape must be [num_layers][max_ngram_size]".into());
            }
            cfg.multipliers
        };

        let pad_compressed_id = cfg.token_map[cfg.pad_token_id as usize] as i64;
        let dead_tokens: HashSet<u32> = cfg.dead_token_ids.into_iter().collect();

        Ok(Self {
            layer_ids: cfg.layer_ids,
            num_embeddings: cfg.num_embeddings,
            max_ngram_size: cfg.max_ngram_size,
            n_heads: cfg.n_heads,
            n_hash_cols,
            head_dim: cfg.head_dim,
            lookback_depth: cfg.max_ngram_size - 1,
            pad_compressed_id,
            dead_tokens,
            token_map: cfg.token_map,
            multipliers,
            primes,
            offsets,
        })
    }

    #[inline]
    pub fn is_dead_token(&self, tok: u32) -> bool {
        self.dead_tokens.contains(&tok)
    }

    #[inline]
    fn compressed_source(&self, tok: u32) -> i64 {
        if self.dead_tokens.contains(&tok) {
            return DEAD_ID;
        }
        self.token_map
            .get(tok as usize)
            .map_or(self.pad_compressed_id, |&c| c as i64)
    }

    /// Computes hash row indices for a single token `(req_idx, tok_idx)` on `layer_idx`.
    ///
    /// Matches `engram.py::_hash_ids_kernel` exactly:
    /// - `lookback_tokens` has length `num_reqs * lookback_depth`, where
    ///   `lookback_tokens[req * lookback_depth + col]` is the token at `chunk_start - 1 - col`
    ///   (or `< 0` when unknown/before sequence start).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn hash_token_layer(
        &self,
        layer_idx: usize,
        req_idx: usize,
        tok_idx: usize,
        chunk_start_pos: i64,
        pos: i64,
        tokens: &[u32],
        lookback_tokens: &[i32],
        out_rows: &mut [u32],
    ) {
        debug_assert_eq!(out_rows.len(), self.n_hash_cols);
        let mults = &self.multipliers[layer_idx];
        let primes = &self.primes[layer_idx];
        let offsets = &self.offsets[layer_idx];

        let mut blocked = false;
        let mut rolling: i64 = 0;

        for (shift, &mult) in mults.iter().enumerate() {
            let lookback_pos = pos - shift as i64;
            let source = if lookback_pos >= chunk_start_pos {
                let batch_idx = tok_idx.saturating_sub(shift);
                self.compressed_source(tokens[batch_idx])
            } else {
                let col = chunk_start_pos - 1 - lookback_pos;
                if col >= 0 && (col as usize) < self.lookback_depth {
                    let wtok = lookback_tokens[req_idx * self.lookback_depth + col as usize];
                    if wtok >= 0 {
                        self.compressed_source(wtok as u32)
                    } else {
                        self.pad_compressed_id
                    }
                } else {
                    self.pad_compressed_id
                }
            };

            if lookback_pos < 0 || source == DEAD_ID {
                blocked = true;
            }
            let value = if blocked {
                self.pad_compressed_id
            } else {
                source
            };
            rolling ^= value.wrapping_mul(mult);

            if shift > 0 {
                let base_col = (shift - 1) * self.n_heads;
                for h in 0..self.n_heads {
                    let col = base_col + h;
                    let hashed = rolling.rem_euclid(primes[col]) + offsets[col];
                    out_rows[col] = hashed as u32;
                }
            }
        }
    }
}
