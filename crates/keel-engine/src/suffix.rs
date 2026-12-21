//! Exact per-sequence and tenant-scoped continuations from bounded committed history.
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};

const MIN: usize = 4;
const MAX: usize = 8;
pub(crate) const MAX_MATCH: usize = 12;
const LENGTHS: usize = MAX - MIN + 1;
pub(crate) const WINDOW: usize = 65_536;
pub(crate) const HEAD_WINDOW: usize = 16_384;
pub(crate) const TAIL_WINDOW_WITH_HEAD: usize = WINDOW - HEAD_WINDOW;
pub(crate) const SHARED_RING_WINDOW: usize = 131_072;
pub(crate) const ASYNC_SUFFIX_BUILD_THRESHOLD: usize = 2_048;
const SHARED_RING_SEPARATOR: u32 = u32::MAX;
const MIN_TABLE_LEN: usize = 256;
const MAX_TABLE_LEN: usize = WINDOW * 2;
const SHARED_MAX_TABLE_LEN: usize = SHARED_RING_WINDOW * 2;
const HASH_MUL: u64 = 0x9e37_79b1_85eb_ca87;
const CANCEL_CHECK_STRIDE: usize = 1024;
const _: () = assert!(WINDOW - MIN <= u16::MAX as usize);
const _: () = assert!(HEAD_WINDOW + TAIL_WINDOW_WITH_HEAD == WINDOW);
const _: () = assert!(MAX_TABLE_LEN.is_power_of_two());
const _: () = assert!(SHARED_MAX_TABLE_LEN.is_power_of_two());

/// Matched host continuation returned by `SuffixDrafter::propose_with_min`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SuffixProposal {
    pub(crate) tokens: Vec<u32>,
    /// Number of exact tokens confirmed, including context beyond the indexed key.
    pub(crate) match_len: usize,
    /// True when the matched history region has enough successor tokens to sustain another full step.
    pub(crate) has_continuation: bool,
}

#[inline]
fn hash_slice(slice: &[u32]) -> u64 {
    slice.iter().fold(0u64, |h, &t| {
        h.wrapping_mul(HASH_MUL).wrapping_add(u64::from(t))
    })
}

#[inline]
fn bucket(hash: u64, mask: usize) -> usize {
    // Mix high bits down so power-of-two masking distributes evenly.
    ((hash ^ (hash >> 32)) as usize) & mask
}

#[inline]
fn table_len_for(token_count: usize, max_table_len: usize) -> usize {
    token_count
        .saturating_mul(2)
        .next_power_of_two()
        .clamp(MIN_TABLE_LEN, max_table_len)
}

/// Immutable prefix index covering the leading `HEAD_WINDOW` (16K) tokens of `> 64K` prompts
/// so system prompts, tool definitions, and repository headers remain matchable throughout Decode.
pub(crate) struct HeadIndex {
    tokens: Vec<u32>,
    latest: [Vec<u32>; LENGTHS],
    previous: Vec<[u16; LENGTHS]>,
}

impl HeadIndex {
    fn build(slice: &[u32], cancel: Option<&AtomicBool>) -> Option<Self> {
        let len = slice.len().min(HEAD_WINDOW);
        let tokens = slice[..len].to_vec();
        let want = table_len_for(len, MAX_TABLE_LEN);
        let mask = want - 1;
        let mut latest: [Vec<u32>; LENGTHS] = std::array::from_fn(|_| vec![0u32; want]);
        let mut previous = vec![[0u16; LENGTHS]; len];

        for start in 0..len.saturating_sub(MIN) {
            if (start & (CANCEL_CHECK_STRIDE - 1)) == 0
                && cancel.is_some_and(|c| c.load(Ordering::Relaxed))
            {
                return None;
            }
            let avail = len.saturating_sub(start + 1);
            if avail < MIN {
                break;
            }
            let max_n = MAX.min(avail);
            let mut h = 0u64;
            for offset in 0..MIN {
                h = h
                    .wrapping_mul(HASH_MUL)
                    .wrapping_add(u64::from(tokens[start + offset]));
            }
            let stored_new = (start + 1) as u32;
            for n in MIN..=max_n {
                if n > MIN {
                    h = h
                        .wrapping_mul(HASH_MUL)
                        .wrapping_add(u64::from(tokens[start + n - 1]));
                }
                let idx = n - MIN;
                let b = bucket(h, mask);
                let slot = &mut latest[idx][b];
                let prev_stored = *slot;
                *slot = stored_new;
                if prev_stored > 0 {
                    let prev_pos = (prev_stored - 1) as usize;
                    if start > prev_pos {
                        let dist = start - prev_pos;
                        if dist <= u16::MAX as usize {
                            previous[start][idx] = dist as u16;
                        }
                    }
                }
            }
        }
        Some(Self {
            tokens,
            latest,
            previous,
        })
    }

    fn propose_len(&self, suffix: &[u32], width: usize) -> Option<SuffixProposal> {
        let n = suffix.len().min(MAX);
        let end = self.tokens.len();
        if !(MIN..=MAX_MATCH).contains(&suffix.len())
            || width == 0
            || width + suffix.len() > end
            || self.latest[0].is_empty()
        {
            return None;
        }
        let mask = self.latest[0].len() - 1;
        let idx = n - MIN;
        let key = hash_slice(&suffix[suffix.len() - n..]);
        let stored = self.latest[idx][bucket(key, mask)];
        let mut hit = (stored > 0).then(|| (stored - 1) as usize);
        let max_steps = width.saturating_add(4);
        let mut steps = 0usize;
        while let Some(start) = hit {
            let next = start + n;
            if next + width <= end
                && next >= suffix.len()
                && self.tokens[next - suffix.len()..next] == *suffix
            {
                let tokens = self.tokens[next..next + width].to_vec();
                let has_continuation = next + width * 2 < end;
                return Some(SuffixProposal {
                    tokens,
                    match_len: suffix.len(),
                    has_continuation,
                });
            }
            steps += 1;
            if steps >= max_steps {
                break;
            }
            let dist = self.previous[start][idx];
            if dist == 0 {
                break;
            }
            hit = start.checked_sub(usize::from(dist));
        }
        None
    }
}

pub(crate) struct SuffixDrafter {
    tokens: VecDeque<u32>,
    base: usize,
    // Direct-mapped power-of-two tables storing `absolute_pos + 1` (`0` = empty).
    // Stale entries with `pos < base` are ignored on lookup without eviction scans.
    latest: [Vec<u32>; LENGTHS],
    // Backward distances fit in `u16` (`max distance <= WINDOW - MIN - 1`). Zero ends a chain.
    previous: VecDeque<[u16; LENGTHS]>,
    head: Option<Box<HeadIndex>>,
    tail_limit: usize,
    pub(crate) pending: bool,
    /// True when the active suffix proposal sits inside a longer repeating region.
    pub(crate) continuing: bool,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self {
            tokens: VecDeque::new(),
            base: 0,
            latest: Default::default(),
            previous: VecDeque::new(),
            head: None,
            tail_limit: WINDOW,
            pending: false,
            continuing: false,
        }
    }
}

impl SuffixDrafter {
    #[inline]
    fn tail_window(&self) -> usize {
        if self.tail_limit == 0 {
            WINDOW
        } else {
            self.tail_limit
        }
    }

    #[cfg(test)]
    pub(crate) fn head_len(&self) -> usize {
        self.head.as_ref().map_or(0, |h| h.tokens.len())
    }

    /// Build a complete `SuffixDrafter` off-thread from pre-sliced head/tail prompt chunks.
    pub(crate) fn build_from_slices(
        head_slice: Option<&[u32]>,
        tail_slice: &[u32],
        tail_base: usize,
        cancel: Option<&AtomicBool>,
    ) -> Option<Self> {
        let head = match head_slice {
            Some(hs) if hs.len() > MIN => Some(Box::new(HeadIndex::build(hs, cancel)?)),
            _ => None,
        };
        let tail_limit = if head.is_some() {
            TAIL_WINDOW_WITH_HEAD
        } else {
            WINDOW
        };
        let mut d = Self {
            base: tail_base,
            head,
            tail_limit,
            ..Default::default()
        };
        let keep = tail_slice.len().min(tail_limit);
        let skip = tail_slice.len() - keep;
        d.base = tail_base + skip;
        d.tokens.reserve(keep);
        d.previous.reserve(keep);
        for &tok in &tail_slice[skip..] {
            d.tokens.push_back(tok);
            d.previous.push_back([0; LENGTHS]);
        }
        if !d.ensure_tables_cancellable(keep, cancel) {
            return None;
        }
        Some(d)
    }

    fn ensure_tables(&mut self, target_tokens: usize) {
        let _ = self.ensure_tables_cancellable(target_tokens, None);
    }

    fn ensure_tables_cancellable(
        &mut self,
        target_tokens: usize,
        cancel: Option<&AtomicBool>,
    ) -> bool {
        let want = table_len_for(target_tokens.min(self.tail_window()), MAX_TABLE_LEN);
        let current = self.latest[0].len();
        if current >= want {
            return true;
        }
        for table in &mut self.latest {
            table.clear();
            table.resize(want, 0);
        }
        for prev in &mut self.previous {
            *prev = [0; LENGTHS];
        }
        let len = self.tokens.len();
        if len > MIN {
            let mask = want - 1;
            for start in 0..len.saturating_sub(MIN) {
                if (start & (CANCEL_CHECK_STRIDE - 1)) == 0
                    && cancel.is_some_and(|c| c.load(Ordering::Relaxed))
                {
                    return false;
                }
                self.index_from_start(start, mask);
            }
        }
        true
    }

    #[inline]
    fn index_from_start(&mut self, start: usize, mask: usize) {
        let avail = self.tokens.len().saturating_sub(start + 1);
        if avail < MIN {
            return;
        }
        let max_n = MAX.min(avail);
        let mut h = 0u64;
        for offset in 0..MIN {
            h = h
                .wrapping_mul(HASH_MUL)
                .wrapping_add(u64::from(self.tokens[start + offset]));
        }
        let pos = self.base + start;
        let stored_new = (pos + 1) as u32;
        for n in MIN..=max_n {
            if n > MIN {
                h = h
                    .wrapping_mul(HASH_MUL)
                    .wrapping_add(u64::from(self.tokens[start + n - 1]));
            }
            let idx = n - MIN;
            let b = bucket(h, mask);
            let slot = &mut self.latest[idx][b];
            let prev_stored = *slot;
            *slot = stored_new;
            if prev_stored > 0 {
                let prev_pos = (prev_stored - 1) as usize;
                if prev_pos >= self.base && pos > prev_pos {
                    let dist = pos - prev_pos;
                    if dist <= u16::MAX as usize {
                        self.previous[start][idx] = dist as u16;
                    }
                }
            }
        }
    }

    fn hash(&self, start: usize, n: usize) -> u64 {
        (start..start + n).fold(0u64, |h, i| {
            h.wrapping_mul(HASH_MUL)
                .wrapping_add(u64::from(self.tokens[i]))
        })
    }

    fn append(&mut self, token: u32) {
        let limit = self.tail_window();
        if self.latest[0].is_empty()
            || self.tokens.len().saturating_add(1) > self.latest[0].len() / 2
        {
            let next_len = self.tokens.len().saturating_add(1).min(limit);
            if self.latest[0].len() < MAX_TABLE_LEN {
                self.ensure_tables(next_len);
            }
        }
        if self.tokens.len() == limit {
            self.tokens.pop_front();
            self.previous.pop_front();
            self.base += 1;
        }
        self.tokens.push_back(token);
        self.previous.push_back([0; LENGTHS]);

        // Index only newly completed n-grams that now have at least one known successor.
        let mask = self.latest[0].len() - 1;
        let len = self.tokens.len();
        for n in MIN..=MAX {
            let Some(start) = len.checked_sub(n + 1) else {
                break;
            };
            let key = self.hash(start, n);
            let idx = n - MIN;
            let pos = self.base + start;
            let b = bucket(key, mask);
            let slot = &mut self.latest[idx][b];
            let prev_stored = *slot;
            *slot = (pos + 1) as u32;
            if prev_stored > 0 {
                let prev_pos = (prev_stored - 1) as usize;
                if prev_pos >= self.base && pos > prev_pos {
                    let dist = pos - prev_pos;
                    if dist <= u16::MAX as usize {
                        self.previous[start][idx] = dist as u16;
                    }
                }
            }
        }
    }

    /// A replay may already include part of the output in the prompt. The
    /// caller supplies the original prompt and the full accepted output.
    pub(crate) fn sync(&mut self, prompt: &[u32], output: &[u32]) {
        let end = prompt.len() + output.len();
        let mut cursor = self.base + self.tokens.len();
        let limit = self.tail_window();
        if cursor > end || end - cursor > limit {
            let pending = self.pending;
            let continuing = self.continuing;
            if prompt.len() > WINDOW {
                let head = HeadIndex::build(&prompt[..HEAD_WINDOW], None).map(Box::new);
                let new_base = end.saturating_sub(TAIL_WINDOW_WITH_HEAD);
                *self = Self {
                    base: new_base,
                    head,
                    tail_limit: TAIL_WINDOW_WITH_HEAD,
                    pending,
                    continuing,
                    ..Default::default()
                };
            } else {
                let new_base = end.saturating_sub(WINDOW);
                *self = Self {
                    base: new_base,
                    head: None,
                    tail_limit: WINDOW,
                    pending,
                    continuing,
                    ..Default::default()
                };
            }
            cursor = self.base;
        }
        let added = end.saturating_sub(cursor);
        if added == 0 {
            return;
        }
        let eff_limit = self.tail_window();
        let target_len = (self.tokens.len() + added).min(eff_limit);
        let bulk_init = self.tokens.is_empty() && added >= MIN * 2;
        if bulk_init {
            self.tokens.reserve(target_len);
            self.previous.reserve(target_len);
            for &token in prompt[cursor.min(prompt.len())..]
                .iter()
                .chain(&output[cursor.saturating_sub(prompt.len())..])
            {
                self.tokens.push_back(token);
                self.previous.push_back([0; LENGTHS]);
            }
            self.ensure_tables(target_len);
            return;
        }
        self.ensure_tables(target_len);
        for &token in prompt[cursor.min(prompt.len())..]
            .iter()
            .chain(&output[cursor.saturating_sub(prompt.len())..])
        {
            self.append(token);
        }
    }

    /// Probe by the last eight tokens at most. Confirm the requested span
    /// against each candidate without extending the hash tables.
    /// Searches the rolling tail first, then the immutable 16K head window for `> 64K` prompts.
    pub(crate) fn propose_with_min(
        &self,
        width: usize,
        min_match: usize,
    ) -> Option<SuffixProposal> {
        let min_n = min_match.clamp(MIN, MAX);
        let end = self.tokens.len();
        if width == 0 || min_match > MAX_MATCH || end < min_match {
            return None;
        }
        let tail_max_n = if !self.latest[0].is_empty() && end >= width + min_n {
            MAX.min(end - width)
        } else {
            0
        };
        let head_max_n = if self.head.is_some() { MAX.min(end) } else { 0 };
        let top_n = tail_max_n.max(head_max_n);
        if top_n < min_n {
            return None;
        }
        let mask = self.latest[0].len().saturating_sub(1);
        let max_steps = width.saturating_add(4);
        let mut suffix_buf = [0u32; MAX_MATCH];
        for n in (min_n..=top_n).rev() {
            let span = n.max(min_match);
            if n <= tail_max_n && !self.latest[0].is_empty() {
                let suffix = end - n;
                let key = self.hash(suffix, n);
                let idx = n - MIN;
                let stored = self.latest[idx][bucket(key, mask)];
                let mut hit = (stored > 0).then(|| (stored - 1) as usize);
                let mut steps = 0usize;
                while let Some(start) = hit.and_then(|p| p.checked_sub(self.base)) {
                    let next = start + n;
                    if next + width <= end
                        && next >= span
                        && (0..span)
                            .all(|i| self.tokens[next - span + i] == self.tokens[end - span + i])
                    {
                        let tokens = self.tokens.range(next..next + width).copied().collect();
                        let has_continuation = next + width * 2 < end;
                        return Some(SuffixProposal {
                            tokens,
                            match_len: span,
                            has_continuation,
                        });
                    }
                    steps += 1;
                    if steps >= max_steps {
                        break;
                    }
                    let distance = self.previous[start][idx];
                    if distance == 0 {
                        break;
                    }
                    hit = (start + self.base).checked_sub(usize::from(distance));
                }
            }
            if let Some(head) = &self.head {
                let suffix_start = end - span;
                for (i, slot) in suffix_buf.iter_mut().take(span).enumerate() {
                    *slot = self.tokens[suffix_start + i];
                }
                if let Some(prop) = head.propose_len(&suffix_buf[..span], width) {
                    return Some(prop);
                }
            }
        }
        None
    }

    #[cfg(test)]
    pub(crate) fn propose(&self, width: usize) -> Option<Vec<u32>> {
        self.propose_with_min(width, MIN).map(|p| p.tokens)
    }
}

/// Tenant-scoped (`cache_scope`) 128K shared suffix ring for cross-turn and cross-request
/// continuation hits within the same tenant, strictly isolated from all other tenants.
#[derive(Default)]
pub(crate) struct SharedSuffixRing {
    tokens: VecDeque<u32>,
    base: usize,
    latest: [Vec<u32>; LENGTHS],
    previous: VecDeque<[u32; LENGTHS]>,
    last_seq_id: Option<u64>,
    pub(crate) last_touch: u64,
}

impl SharedSuffixRing {
    fn ensure_tables(&mut self, target_tokens: usize) {
        let want = table_len_for(target_tokens.min(SHARED_RING_WINDOW), SHARED_MAX_TABLE_LEN);
        if self.latest[0].len() >= want {
            return;
        }
        for table in &mut self.latest {
            table.clear();
            table.resize(want, 0);
        }
        for prev in &mut self.previous {
            *prev = [0; LENGTHS];
        }
        let len = self.tokens.len();
        if len > MIN {
            let mask = want - 1;
            for start in 0..len.saturating_sub(MIN) {
                self.index_from_start(start, mask);
            }
        }
    }

    #[inline]
    fn index_from_start(&mut self, start: usize, mask: usize) {
        let avail = self.tokens.len().saturating_sub(start + 1);
        if avail < MIN {
            return;
        }
        let max_n = MAX.min(avail);
        let mut h = 0u64;
        for offset in 0..MIN {
            let tok = self.tokens[start + offset];
            if tok == SHARED_RING_SEPARATOR {
                return;
            }
            h = h.wrapping_mul(HASH_MUL).wrapping_add(u64::from(tok));
        }
        let pos = self.base + start;
        let stored_new = (pos + 1) as u32;
        for n in MIN..=max_n {
            if n > MIN {
                let tok = self.tokens[start + n - 1];
                if tok == SHARED_RING_SEPARATOR {
                    break;
                }
                h = h.wrapping_mul(HASH_MUL).wrapping_add(u64::from(tok));
            }
            let idx = n - MIN;
            let b = bucket(h, mask);
            let slot = &mut self.latest[idx][b];
            let prev_stored = *slot;
            *slot = stored_new;
            if prev_stored > 0 {
                let prev_pos = (prev_stored - 1) as usize;
                if prev_pos >= self.base && pos > prev_pos {
                    let dist = pos - prev_pos;
                    if dist <= u32::MAX as usize {
                        self.previous[start][idx] = dist as u32;
                    }
                }
            }
        }
    }

    fn append_one(&mut self, token: u32) {
        if self
            .base
            .saturating_add(self.tokens.len())
            .saturating_add(1)
            >= u32::MAX as usize
        {
            self.tokens.clear();
            self.previous.clear();
            self.base = 0;
            self.last_seq_id = None;
            for table in &mut self.latest {
                table.fill(0);
            }
        }
        if self.latest[0].is_empty()
            || self.tokens.len().saturating_add(1) > self.latest[0].len() / 2
        {
            let next_len = self.tokens.len().saturating_add(1).min(SHARED_RING_WINDOW);
            if self.latest[0].len() < SHARED_MAX_TABLE_LEN {
                self.ensure_tables(next_len);
            }
        }
        if self.tokens.len() == SHARED_RING_WINDOW {
            self.tokens.pop_front();
            self.previous.pop_front();
            self.base += 1;
        }
        self.tokens.push_back(token);
        self.previous.push_back([0; LENGTHS]);
        if token == SHARED_RING_SEPARATOR {
            return;
        }

        let mask = self.latest[0].len() - 1;
        let len = self.tokens.len();
        for n in MIN..=MAX {
            let Some(start) = len.checked_sub(n + 1) else {
                break;
            };
            let mut h = 0u64;
            let mut has_sep = false;
            for i in start..start + n {
                let tok = self.tokens[i];
                if tok == SHARED_RING_SEPARATOR {
                    has_sep = true;
                    break;
                }
                h = h.wrapping_mul(HASH_MUL).wrapping_add(u64::from(tok));
            }
            if has_sep {
                continue;
            }
            let idx = n - MIN;
            let pos = self.base + start;
            let b = bucket(h, mask);
            let slot = &mut self.latest[idx][b];
            let prev_stored = *slot;
            *slot = (pos + 1) as u32;
            if prev_stored > 0 {
                let prev_pos = (prev_stored - 1) as usize;
                if prev_pos >= self.base && pos > prev_pos {
                    let dist = pos - prev_pos;
                    if dist <= u32::MAX as usize {
                        self.previous[start][idx] = dist as u32;
                    }
                }
            }
        }
    }

    /// Incrementally append tokens from `seq_id`, inserting a boundary separator whenever
    /// switching between sequences so n-grams never bridge distinct requests.
    pub(crate) fn append_for_seq(&mut self, seq_id: u64, toks: &[u32], touch: u64) {
        if toks.is_empty() {
            return;
        }
        self.last_touch = touch;
        if self.last_seq_id.is_some_and(|prev| prev != seq_id) {
            self.append_one(SHARED_RING_SEPARATOR);
        }
        let cap = toks.len().min(SHARED_RING_WINDOW);
        let start = toks.len() - cap;
        let target = (self.tokens.len() + cap).min(SHARED_RING_WINDOW);
        self.ensure_tables(target);
        for &tok in &toks[start..] {
            if tok != SHARED_RING_SEPARATOR {
                self.append_one(tok);
            }
        }
        // An append may reset the position space partway through this sequence.
        self.last_seq_id = Some(seq_id);
    }

    /// Confirm the entire match within a single retained sequence segment.
    pub(crate) fn propose_for_tail(
        &self,
        tail: &[u32],
        width: usize,
        min_match: usize,
    ) -> Option<SuffixProposal> {
        let min_n = min_match.clamp(MIN, MAX);
        let end = self.tokens.len();
        if width == 0
            || min_match > MAX_MATCH
            || tail.len() < min_match.max(MIN)
            || width + min_n > end
            || self.latest[0].is_empty()
        {
            return None;
        }
        let mask = self.latest[0].len() - 1;
        let max_steps = width.saturating_add(4);
        let top_n = MAX.min(tail.len()).min(end - width);
        for n in (min_n..=top_n).rev() {
            let span = n.max(min_match);
            let suffix = &tail[tail.len() - span..];
            if suffix.contains(&SHARED_RING_SEPARATOR) {
                continue;
            }
            let key = hash_slice(&suffix[suffix.len() - n..]);
            let idx = n - MIN;
            let stored = self.latest[idx][bucket(key, mask)];
            let mut hit = (stored > 0).then(|| (stored - 1) as usize);
            let mut steps = 0usize;
            while let Some(start) = hit.and_then(|p| p.checked_sub(self.base)) {
                let next = start + n;
                if next + width <= end
                    && next >= span
                    && (0..span).all(|i| self.tokens[next - span + i] == suffix[i])
                    && (0..width).all(|i| self.tokens[next + i] != SHARED_RING_SEPARATOR)
                {
                    let tokens = self.tokens.range(next..next + width).copied().collect();
                    let has_continuation = next + width * 2 < end
                        && (width..=width * 2)
                            .all(|i| self.tokens[next + i] != SHARED_RING_SEPARATOR);
                    return Some(SuffixProposal {
                        tokens,
                        match_len: span,
                        has_continuation,
                    });
                }
                steps += 1;
                if steps >= max_steps {
                    break;
                }
                let distance = self.previous[start][idx];
                if distance == 0 {
                    break;
                }
                hit = (start + self.base).checked_sub(distance as usize);
            }
        }
        None
    }
}

struct SuffixBuildJob {
    req_id: u64,
    epoch: u32,
    head_slice: Option<Vec<u32>>,
    tail_slice: Vec<u32>,
    tail_base: usize,
    cancel: Arc<AtomicBool>,
}

pub(crate) struct SuffixBuildResult {
    pub(crate) req_id: u64,
    pub(crate) epoch: u32,
    pub(crate) cancel: Arc<AtomicBool>,
    pub(crate) drafter: Box<SuffixDrafter>,
}

/// Lazy background worker that constructs 64K / dual-window `SuffixDrafter` tables
/// off the reactor thread with cooperative atomic cancellation on abort or finish.
#[derive(Default)]
pub(crate) struct SuffixBuildPool {
    tx: Option<SyncSender<SuffixBuildJob>>,
    rx: Option<Receiver<SuffixBuildResult>>,
    worker: Option<JoinHandle<()>>,
}

impl SuffixBuildPool {
    fn ensure_started(&mut self) {
        if self.tx.is_some() {
            return;
        }
        let (job_tx, job_rx) = mpsc::sync_channel::<SuffixBuildJob>(32);
        let (res_tx, res_rx) = mpsc::sync_channel::<SuffixBuildResult>(8);
        let handle = thread::Builder::new()
            .name("keel-suffix-builder".into())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    if job.cancel.load(Ordering::Relaxed) {
                        continue;
                    }
                    if let Some(drafter) = SuffixDrafter::build_from_slices(
                        job.head_slice.as_deref(),
                        &job.tail_slice,
                        job.tail_base,
                        Some(&job.cancel),
                    ) && !job.cancel.load(Ordering::Relaxed)
                        && res_tx
                            .send(SuffixBuildResult {
                                cancel: job.cancel,
                                req_id: job.req_id,
                                epoch: job.epoch,
                                drafter: Box::new(drafter),
                            })
                            .is_err()
                    {
                        break;
                    }
                }
            })
            .expect("spawn keel-suffix-builder");
        self.tx = Some(job_tx);
        self.rx = Some(res_rx);
        self.worker = Some(handle);
    }

    /// Keep prompt copies and completed tables bounded. Under backpressure
    /// the reactor uses neural drafts and can retry on a later wave.
    pub(crate) fn submit(
        &mut self,
        req_id: u64,
        epoch: u32,
        prompt: &[u32],
    ) -> Option<Arc<AtomicBool>> {
        let cancel = Arc::new(AtomicBool::new(false));
        self.ensure_started();
        let (head_slice, tail_slice, tail_base) = if prompt.len() > WINDOW {
            let tail_start = prompt.len() - TAIL_WINDOW_WITH_HEAD;
            (
                Some(prompt[..HEAD_WINDOW].to_vec()),
                prompt[tail_start..].to_vec(),
                tail_start,
            )
        } else {
            (None, prompt.to_vec(), 0)
        };
        self.tx
            .as_ref()?
            .try_send(SuffixBuildJob {
                req_id,
                epoch,
                head_slice,
                tail_slice,
                tail_base,
                cancel: Arc::clone(&cancel),
            })
            .ok()?;
        Some(cancel)
    }

    /// Drain all completed background builds without blocking the reactor thread.
    pub(crate) fn drain_ready(&mut self, out: &mut Vec<SuffixBuildResult>) {
        if let Some(rx) = &self.rx {
            while let Ok(res) = rx.try_recv() {
                out.push(res);
            }
        }
    }
}

impl Drop for SuffixBuildPool {
    fn drop(&mut self) {
        self.tx.take();
        // Unblock a worker publishing into a full result queue before joining.
        self.rx.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_then_most_recent_with_enough_successors() {
        let mut d = SuffixDrafter::default();
        let prompt = [
            7, 1, 2, 3, 4, 10, 11, 7, 1, 2, 3, 4, 20, 21, 0, 1, 2, 3, 4, 30, 31,
        ];
        d.sync(&[1, 2, 3, 9], &[1, 2, 3]);
        assert_eq!(d.propose(2), None);
        let mut d = SuffixDrafter::default();
        d.sync(&prompt, &[7, 1, 2, 3, 4]);
        assert_eq!(d.propose(2), Some(vec![20, 21]));
        d.sync(&prompt, &[7, 1, 2, 3, 4, 20]);
        assert_eq!(d.propose(2), Some(vec![21, 0]));
        let mut repeated = SuffixDrafter::default();
        repeated.sync(&[9; 9], &[]);
        assert_eq!(repeated.propose(4), Some(vec![9; 4]));
        assert_eq!(repeated.propose(6), None);
    }

    #[test]
    fn window_64k_matches_long_context_and_enforces_precision_thresholds() {
        let mut d = SuffixDrafter::default();
        let mut prompt: Vec<u32> = (1000..(1000 + 60_000)).collect();
        prompt[200..214].copy_from_slice(&[11, 12, 13, 14, 15, 16, 91, 92, 93, 94, 95, 96, 97, 98]);
        d.sync(&prompt, &[12, 13, 14, 15, 16]);
        assert!(d.propose_with_min(4, 6).is_none());
        let p5 = d.propose_with_min(4, 5).expect("5-token match across 60K");
        assert_eq!(p5.tokens, vec![91, 92, 93, 94]);
        assert_eq!(p5.match_len, 5);
        assert!(p5.has_continuation);

        let mut d6 = SuffixDrafter::default();
        d6.sync(&prompt, &[11, 12, 13, 14, 15, 16]);
        let p6 = d6.propose_with_min(4, 6).expect("6-token match across 60K");
        assert_eq!(p6.tokens, vec![91, 92, 93, 94]);
        assert_eq!(p6.match_len, 6);
        assert!(p6.has_continuation);
    }

    #[test]
    fn extended_tail_uses_older_exact_context_when_recent_template_diverges() {
        let tail: Vec<_> = (1..=12).collect();
        let mut prompt = tail.clone();
        prompt.extend([13, 14, 15, 99]);
        prompt.extend_from_slice(&tail[4..]);
        prompt.extend([20, 21, 22]);
        let mut d = SuffixDrafter::default();
        d.sync(&prompt, &tail);
        assert_eq!(d.propose_with_min(3, 8).unwrap().tokens, [20, 21, 22]);
        let confirmed = d.propose_with_min(3, 12).unwrap();
        assert_eq!(confirmed.tokens, [13, 14, 15]);
        assert_eq!(confirmed.match_len, 12);
        assert!(d.propose_with_min(3, 13).is_none());
        let mut short = SuffixDrafter::default();
        short.sync(&prompt[16..], &tail);
        assert!(short.propose_with_min(3, 10).is_none());
    }

    #[test]
    fn continuation_requires_a_bonus_anchor_between_drafts() {
        let mut d = SuffixDrafter::default();
        d.sync(&[1, 2, 3, 4, 5, 10], &[1, 2, 3, 4, 5]);
        assert!(!d.propose_with_min(3, 5).unwrap().has_continuation);
        let mut longer = SuffixDrafter::default();
        longer.sync(&[1, 2, 3, 4, 5, 10, 11], &[1, 2, 3, 4, 5]);
        assert!(longer.propose_with_min(3, 5).unwrap().has_continuation);
    }

    #[test]
    fn dual_window_128k_matches_head_and_tail_while_bounding_memory() {
        let mut d = SuffixDrafter::default();
        let mut prompt: Vec<u32> = (10_000..(10_000 + 131_072)).collect();
        // System prompt needle inside the leading 16K head window.
        prompt[512..524].copy_from_slice(&[21, 22, 23, 24, 25, 26, 301, 302, 303, 304, 305, 306]);
        // Needle inside the unindexed middle gap [16K .. 128K - 48K).
        prompt[40_000..40_010].copy_from_slice(&[31, 32, 33, 34, 35, 36, 401, 402, 403, 404]);
        // Recent needle inside the trailing 48K tail window.
        prompt[100_000..100_010].copy_from_slice(&[41, 42, 43, 44, 45, 46, 501, 502, 503, 504]);

        d.sync(&prompt, &[21, 22, 23, 24, 25, 26]);
        assert_eq!(d.head_len(), HEAD_WINDOW);
        assert_eq!(d.tokens.len(), TAIL_WINDOW_WITH_HEAD);
        assert_eq!(d.head_len() + d.tokens.len(), WINDOW);
        // Hits 16K head window!
        let hit_head = d.propose_with_min(4, 6).expect("head 16K match");
        assert_eq!(hit_head.tokens, vec![301, 302, 303, 304]);

        // Middle gap is unindexed.
        let mut d_mid = SuffixDrafter::default();
        d_mid.sync(&prompt, &[31, 32, 33, 34, 35, 36]);
        assert!(d_mid.propose_with_min(4, 6).is_none());

        // Tail 48K hits and takes priority on equal match length.
        let mut d_tail = SuffixDrafter::default();
        d_tail.sync(&prompt, &[41, 42, 43, 44, 45, 46]);
        let hit_tail = d_tail.propose_with_min(4, 6).expect("tail 48K match");
        assert_eq!(hit_tail.tokens, vec![501, 502, 503, 504]);
    }

    #[test]
    fn eviction_and_rewind_bound_the_index() {
        let mut d = SuffixDrafter::default();
        let prompt: Vec<_> = (0..(WINDOW * 2) as u32).collect();
        d.sync(&prompt, &[]);
        // Unindexed middle gap does not match.
        d.sync(&prompt, &[20_000, 20_001, 20_002, 20_003]);
        assert_eq!(d.propose(2), None);
        // Head 16K matches.
        d.sync(&prompt, &[20_000, 20_001, 20_002, 20_003, 0, 1, 2, 3]);
        assert_eq!(d.propose(2), Some(vec![4, 5]));
        for &t in &prompt[..WINDOW + 64] {
            d.append(t);
        }
        assert!(d.tokens.len() <= WINDOW);
        assert!(d.head_len() + d.tokens.len() <= WINDOW);
        for table in &d.latest {
            assert!(table.len() <= MAX_TABLE_LEN);
        }
        d.sync(&[0, 1, 2, 3, 77, 88], &[0, 1, 2, 3]);
        assert_eq!(d.propose(2), Some(vec![77, 88]));
    }

    #[test]
    fn extended_matches_respect_head_and_ring_boundaries() {
        let key: Vec<u32> = (1..=12).collect();
        let mut source = key.clone();
        source.extend([13, 14, 15, 99]);
        source.extend_from_slice(&key[4..]);
        source.extend([21, 22, 23]);
        let mut ring = SharedSuffixRing::default();
        ring.append_for_seq(1, &source, 1);
        source.resize(WINDOW + 1, 90);
        let mut d = SuffixDrafter::default();
        d.sync(&source, &key);
        for n in 8..=13 {
            let expected = match n {
                8 => Some(vec![21, 22, 23]),
                9..=12 => Some(vec![13, 14, 15]),
                _ => None,
            };
            assert_eq!(d.propose_with_min(3, n).map(|p| p.tokens), expected);
            assert_eq!(
                ring.propose_for_tail(&key, 3, n).map(|p| p.tokens),
                expected
            );
        }
        let mut separated = SharedSuffixRing::default();
        separated.append_for_seq(1, &key[..4], 1);
        separated.append_for_seq(2, &source[4..15], 2);
        assert!(separated.propose_for_tail(&key, 3, 12).is_none());
        let head = HeadIndex::build(&source[4..15], None).unwrap();
        assert!(head.propose_len(&key, 3).is_none());
    }

    #[test]
    fn shared_position_wrap_preserves_the_sequence_boundary() {
        let mut ring = SharedSuffixRing {
            base: u32::MAX as usize - 2,
            ..Default::default()
        };
        ring.append_for_seq(1, &[0, 1, 2, 3, 4, 5, 6], 1);
        ring.append_for_seq(2, &[7, 8, 9], 2);
        assert_eq!(ring.base, 0);
        assert!(ring.propose_for_tail(&[1, 2, 3, 4, 5, 6], 3, 6).is_none());
        assert_eq!(ring.tokens[6], SHARED_RING_SEPARATOR);
    }

    #[test]
    fn shared_continuation_checks_the_last_successor_after_the_bonus() {
        let mut ring = SharedSuffixRing::default();
        ring.append_for_seq(1, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 1);
        ring.append_for_seq(2, &[11], 2);
        let proposal = ring.propose_for_tail(&[1, 2, 3, 4, 5, 6], 2, 6).unwrap();
        assert_eq!(proposal.tokens, [7, 8]);
        assert!(!proposal.has_continuation);
    }

    #[test]
    fn shared_suffix_ring_matches_across_turns_and_separates_sequences() {
        let mut ring = SharedSuffixRing::default();
        ring.append_for_seq(1, &[10, 11, 12, 13, 14, 15, 91, 92, 93, 94, 95], 1);
        ring.append_for_seq(2, &[50, 51, 52, 53, 54, 55, 60, 61], 2);

        // Cross-turn hit from seq 1.
        let hit = ring
            .propose_for_tail(&[10, 11, 12, 13, 14, 15], 4, 6)
            .expect("shared ring match");
        assert_eq!(hit.tokens, vec![91, 92, 93, 94]);

        // Seam spanning seq 1 end + seq 2 start must NEVER match (separator guard).
        assert!(
            ring.propose_for_tail(&[93, 94, 95, 50, 51, 52], 2, 6)
                .is_none()
        );
    }

    #[test]
    fn saturated_suffix_queue_yields_to_neural_drafting_and_can_retry() {
        let (tx, rx) = mpsc::sync_channel(1);
        let mut pool = SuffixBuildPool {
            tx: Some(tx),
            rx: None,
            worker: None,
        };
        assert!(pool.submit(1, 0, &[1; 32]).is_some());
        assert!(pool.submit(2, 0, &[2; 32]).is_none());
        assert_eq!(rx.try_recv().unwrap().req_id, 1);
        assert!(pool.submit(2, 0, &[2; 32]).is_some());
        assert_eq!(rx.try_recv().unwrap().req_id, 2);
    }

    #[test]
    fn async_build_pool_builds_dual_window_and_supports_cancellation() {
        let mut pool = SuffixBuildPool::default();
        let mut prompt: Vec<u32> = (1000..(1000 + 80_000)).collect();
        prompt[100..112].copy_from_slice(&[71, 72, 73, 74, 75, 76, 801, 802, 803, 804, 805, 806]);

        let cancel_aborted = pool.submit(1, 1, &prompt).unwrap();
        cancel_aborted.store(true, Ordering::Relaxed);
        let _keep = pool.submit(2, 1, &prompt).unwrap();

        let mut ready = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !ready.iter().any(|r: &SuffixBuildResult| r.req_id == 2) {
            assert!(std::time::Instant::now() < deadline);
            pool.drain_ready(&mut ready);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        let mut built = ready.into_iter().find(|r| r.req_id == 2).unwrap().drafter;
        built.sync(&prompt, &[71, 72, 73, 74, 75, 76]);
        let hit = built.propose_with_min(4, 6).expect("async head match");
        assert_eq!(hit.tokens, vec![801, 802, 803, 804]);
    }
}
