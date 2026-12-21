//! A passive receiver must preserve deferred reclamation, expired entries
//! and staged transactions. Only the low-level prefix codec is shared with
//! the maintenance snapshot, which settles debt and filters the tree.
use super::*;
use serde::de::DeserializeOwned;
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use std::time::Duration;

const VERSION: u8 = 1;
const TAIL: u8 = 2;

#[derive(Serialize, Deserialize)]
struct Header {
    version: u8,
    binding: [u8; 32],
    epoch_ms: u64,
    phase_ns: u32,
    cursor: usize,
    retained: u64,
}

#[derive(Serialize, Deserialize)]
struct Domain<P> {
    stats: HistoryStats,
    debt: Option<P>,
    records: u32,
    pages: u64,
    // Allocation choices can affect eviction only with a byte ceiling.
    byte_charge: Option<usize>,
}

/// An independent image at the same boundary as the first journal entry.
pub struct FrozenHistory<P> {
    epoch: u64,
    header: Vec<u8>,
    domains: Vec<(Domain<P>, keel_pages::FrozenPrefix<P, u64>)>,
    transactions: Vec<u8>,
}

fn write_stamp<P: SnapshotKey>(
    out: &mut Vec<u8>,
    partition: P,
    stamp: u64,
    epoch_ms: u64,
) -> io::Result<()> {
    partition.write(out)?;
    let offset = i64::try_from(i128::from(stamp) - i128::from(epoch_ms))
        .map_err(|_| io::Error::other("history timestamp outside migration range"))?;
    out.write_all(&offset.to_le_bytes())
}

impl<P: SnapshotKey + Serialize> FrozenHistory<P> {
    pub fn encode(self) -> Result<Vec<u8>, String> {
        let mut out = self.header;
        for (domain, index) in self.domains {
            out = postcard::to_extend(&domain, out).map_err(|_| "cannot encode history domain")?;
            let size = index
                .write_snapshot(&mut out, |out, p, t| write_stamp(out, p, t, self.epoch))
                .map_err(|_| "cannot encode history prefix")?;
            if size.records != domain.records || size.pages != domain.pages {
                return Err("incomplete history prefix export".into());
            }
        }
        out.extend_from_slice(&self.transactions);
        Ok(out)
    }
}

fn decode<T: DeserializeOwned>(input: &mut &[u8]) -> Result<T, String> {
    let (value, rest) =
        postcard::take_from_bytes(input).map_err(|_| "invalid history migration record")?;
    *input = rest;
    Ok(value)
}

impl SystemClock {
    // Keep the phase of the millisecond tick. On import the local reference
    // already includes the transfer pause, so reads age by that interval.
    fn at(&self, reference: Instant) -> Result<(u64, u32), String> {
        let ns = i128::from(self.epoch) * 1_000_000
            + reference.saturating_duration_since(self.start).as_nanos() as i128
            - self.start.saturating_duration_since(reference).as_nanos() as i128;
        let ms = u64::try_from(ns.div_euclid(1_000_000))
            .map_err(|_| "history clock outside migration range")?;
        Ok((ms, ns.rem_euclid(1_000_000) as u32))
    }
}

impl<I, P> HistorySession<I, P>
where
    I: Copy + Ord + Hash + Serialize + DeserializeOwned,
    P: SnapshotKey + Serialize + DeserializeOwned,
{
    fn binding(&self) -> Result<[u8; 32], String> {
        let bytes = postcard::to_stdvec(&(P::codec(), &self.store.config, self.budget))
            .map_err(|_| "cannot encode history binding")?;
        Ok(Sha256::digest(bytes).into())
    }

    /// Append a deterministic live image to the policy envelope. The caller
    /// authenticates the envelope and bounds its size before decoding.
    pub fn write_migration(&self, out: Vec<u8>, reference: Instant) -> Result<Vec<u8>, String> {
        self.encode_image(out, reference, false)
    }

    /// Capture the immutable base and start recording on the same owner turn.
    pub fn begin_migration(&mut self, reference: Instant) -> Result<Vec<u8>, String> {
        if self.copy.is_some() || self.store.history.iter().any(|h| h.journal.is_some()) {
            return Err("history migration already active".into());
        }
        let base = self.write_migration(Vec::new(), reference)?;
        let (epoch, _) = self.store.clock.at(reference)?;
        self.start_log(epoch);
        Ok(base)
    }

    fn start_log(&mut self, epoch: u64) {
        let limit = journal::MAX_LOG / self.store.history.len();
        for h in &mut self.store.history {
            h.journal = Some(journal::Journal::new(epoch, limit));
        }
    }

    /// Copy one slice at a time while the live owner keeps serving requests.
    pub fn precopy(&mut self) -> Result<bool, String> {
        if self.store.history.iter().any(|h| h.journal.is_some()) {
            return Err("history migration already active".into());
        }
        let (i, parts) = self.copy.get_or_insert_with(|| {
            (
                0,
                self.store
                    .history
                    .iter_mut()
                    .map(|h| h.index.begin_prefix_copy())
                    .collect(),
            )
        });
        if let Some(part) = parts.get_mut(*i)
            && part.advance(&self.store.history[*i].index)?
        {
            *i += 1;
        }
        Ok(*i == parts.len())
    }

    pub fn freeze_migration(&mut self, reference: Instant) -> Result<FrozenHistory<P>, String> {
        let (i, parts) = self.copy.as_ref().ok_or("history precopy missing")?;
        if *i != self.store.history.len() || *i != parts.len() {
            return Err("incomplete history precopy".into());
        }
        let header = self.image_header(reference, false)?;
        let epoch = header.epoch_ms;
        let header = postcard::to_stdvec(&header).map_err(|_| "cannot encode history header")?;
        let transactions = self.transactions(Vec::new())?;
        let (_, parts) = self.copy.take().unwrap();
        let mut domains = Vec::with_capacity(parts.len());
        for (h, part) in self.store.history.iter_mut().zip(parts) {
            domains.push((Self::domain_header(h), part.freeze(&mut h.index)?));
        }
        self.start_log(epoch);
        Ok(FrozenHistory {
            epoch,
            header,
            domains,
            transactions,
        })
    }

    /// Release source-side buffers on retirement or abort.
    pub fn end_migration(&mut self) {
        self.copy = None;
        for h in &mut self.store.history {
            h.index.cancel_prefix_copy();
            h.journal = None;
        }
    }

    /// Cumulative tree edits plus the current counters and open transactions.
    /// Apply just the final tail to a passive instance of the original base.
    pub fn write_migration_tail(
        &self,
        out: Vec<u8>,
        reference: Instant,
    ) -> Result<Vec<u8>, String> {
        self.encode_image(out, reference, true)
    }

    fn image_header(&self, reference: Instant, tail: bool) -> Result<Header, String> {
        let (epoch_ms, phase_ns) = self.store.clock.at(reference)?;
        let header = Header {
            version: if tail { TAIL } else { VERSION },
            binding: self.binding()?,
            epoch_ms,
            phase_ns,
            cursor: self.store.maintenance_cursor,
            retained: self.retained,
        };
        Ok(header)
    }

    fn domain_header(h: &History<P>) -> Domain<P> {
        let size = h.index.size();
        Domain {
            stats: h.stats.clone(),
            debt: h.debt,
            records: size.records,
            pages: size.pages,
            byte_charge: (h.policy.bytes != usize::MAX).then(|| h.index.active_bytes()),
        }
    }

    fn encode_image(
        &self,
        mut out: Vec<u8>,
        reference: Instant,
        tail: bool,
    ) -> Result<Vec<u8>, String> {
        let header = self.image_header(reference, tail)?;
        let epoch_ms = header.epoch_ms;
        out = postcard::to_extend(&header, out).map_err(|_| "cannot encode history header")?;
        for h in &self.store.history {
            let size = h.index.size();
            let domain = Self::domain_header(h);
            out = postcard::to_extend(&domain, out).map_err(|_| "cannot encode history domain")?;
            if tail {
                let log = h
                    .journal
                    .as_ref()
                    .ok_or("history migration not active")?
                    .bytes()?;
                out = postcard::to_extend(&log.len(), out)
                    .map_err(|_| "cannot encode history log length")?;
                out.extend_from_slice(log);
                continue;
            }
            let written = h
                .index
                .write_snapshot(
                    &mut out,
                    |_, _| true,
                    |out, partition, stamp| write_stamp(out, partition, stamp, epoch_ms),
                )
                .map_err(|_| "cannot encode history prefix")?;
            if written != size {
                return Err("incomplete history prefix export".into());
            }
        }
        self.transactions(out)
    }

    fn transactions(&self, out: Vec<u8>) -> Result<Vec<u8>, String> {
        let mut pending: Vec<_> = self.pending.iter().collect();
        let mut chains: Vec<_> = self.chains.iter().collect();
        pending.sort_unstable_by_key(|&(id, _)| *id);
        chains.sort_unstable_by_key(|&(key, _)| *key);
        postcard::to_extend(&(pending, chains), out)
            .map_err(|_| "cannot encode history transactions".into())
    }

    /// Build a separate session without observing, committing or expiring
    /// anything. The caller can validate its own request references before
    /// installing the replacement.
    pub fn read_migration(&self, input: &[u8], reference: Instant) -> Result<Self, String> {
        self.decode_image(input, reference, None)
    }

    /// Consume an isolated base once. Rebase its clock to the final estimate
    /// of the source origin without observing the target's wall time.
    pub fn read_migration_tail(
        &self,
        base: Self,
        staged_at: Instant,
        input: &[u8],
        reference: Instant,
    ) -> Result<Self, String> {
        self.decode_image(input, reference, Some((base, staged_at)))
    }

    fn decode_image(
        &self,
        mut input: &[u8],
        reference: Instant,
        base: Option<(Self, Instant)>,
    ) -> Result<Self, String> {
        let tail = base.is_some();
        let header: Header = decode(&mut input)?;
        if header.version != (if tail { TAIL } else { VERSION })
            || header.binding != self.binding()?
            || header.cursor >= self.store.history.len()
            || header.phase_ns >= 1_000_000
        {
            return Err("incompatible history migration header".into());
        }
        let clock = SystemClock {
            epoch: header.epoch_ms,
            floor: 0,
            start: reference
                .checked_sub(Duration::from_nanos(header.phase_ns.into()))
                .ok_or("invalid history clock reference")?,
        };
        let mut store = if let Some((base, staged_at)) = base {
            if base.binding()? != header.binding
                || base.store.clock.at(staged_at)? != (header.epoch_ms, header.phase_ns)
            {
                return Err("history log does not match staged base".into());
            }
            let mut store = base.store;
            store.clock = SystemClock {
                floor: store.clock.floor,
                ..clock
            };
            store
        } else {
            HistoryStore::with_clock(self.store.config.clone(), clock)?
        };
        store.maintenance_cursor = header.cursor;
        let base_floor = store.clock.floor.max(header.epoch_ms);
        let mut watermark = base_floor;
        for id in 0..store.history.len() {
            let d: Domain<P> = decode(&mut input)?;
            let h = &store.history[id];
            if d.stats.domain != h.stats.domain
                || d.stats.max_pages != h.stats.max_pages
                || d.stats.max_bytes != h.stats.max_bytes
                || d.stats.max_records != h.stats.max_records
            {
                return Err("incompatible history domain".into());
            }
            // A retune may leave the tree above every current ceiling.
            // Bound expansion by the encoded stream (32 keys per 4-byte
            // dictionary reference), then verify the exact live counts.
            let limit = IndexSize {
                pages: d.pages,
                records: d.records,
            };
            if tail {
                let len: usize = decode(&mut input)?;
                if len > journal::MAX_LOG / store.history.len() || len > input.len() {
                    return Err("invalid history log length".into());
                }
                let (log, rest) = input.split_at(len);
                input = rest;
                store.change(id, |h| {
                    watermark = watermark.max(journal::replay(
                        &mut h.index,
                        log,
                        header.epoch_ms,
                        base_floor,
                    )?);
                    if h.index.size() != limit
                        || d.byte_charge
                            != (h.policy.bytes != usize::MAX).then(|| h.index.active_bytes())
                    {
                        return Err("history replay charge mismatch".to_string());
                    }
                    h.debt = d.debt;
                    h.stats = d.stats;
                    Ok(())
                })?;
                continue;
            }
            if d.pages > (input.len() as u64).saturating_mul(8)
                || d.records as usize > input.len() / 17
            {
                return Err("history prefix exceeds migration frame".into());
            }
            let byte_limit = input.len().saturating_mul(128);
            let mut previous = u64::MAX;
            let index = HistoryIndex::read_snapshot_bounded(&mut input, limit, byte_limit, |r| {
                let partition = P::read(r)?;
                let mut raw = [0; 8];
                r.read_exact(&mut raw)?;
                let stamp = header
                    .epoch_ms
                    .checked_add_signed(i64::from_le_bytes(raw))
                    .filter(|&stamp| stamp <= previous)
                    .ok_or_else(|| io::Error::other("invalid history timestamp"))?;
                watermark = watermark.max(stamp);
                previous = stamp;
                Ok((partition, stamp))
            })
            .map_err(|e| format!("invalid history prefix in domain {id}: {e}"))?;
            if index.size() != limit
                || d.byte_charge != (h.policy.bytes != usize::MAX).then(|| index.active_bytes())
            {
                return Err("history prefix charge mismatch".into());
            }
            store.change(id, |h| {
                h.index = index;
                h.debt = d.debt;
                h.stats = d.stats;
            });
        }
        // A delayed checkpoint can underestimate the source elapsed time.
        // Fresh assignments must follow the last replayed write in MRU order.
        if tail {
            let bound = Instant::now()
                .checked_sub(Duration::from_millis(watermark - header.epoch_ms))
                .ok_or("history watermark outside local clock range")?;
            store.clock.start = store.clock.start.min(bound);
        }
        store.clock.floor = watermark;
        let mut result = Self::new(store, self.budget as usize);
        result.restore_transactions(&mut input)?;
        if !input.is_empty() || result.retained != header.retained {
            return Err("invalid history migration trailer".into());
        }
        Ok(result)
    }

    fn restore_transactions(&mut self, input: &mut &[u8]) -> Result<(), String> {
        let mut users = HashMap::new();
        let mut totals = vec![(0u64, 0u64); self.store.history.len()];
        let mut last = None;
        for _ in 0..decode::<usize>(input)? {
            let (id, p): (I, Pending<P>) = decode(input)?;
            if last.is_some_and(|i| i >= id)
                || p.domain >= totals.len()
                || (p.committed && p.max_extra == 0)
                || (p.prior.is_some() && p.max_extra != 0)
            {
                return Err("invalid pending history transaction".into());
            }
            if p.prior.is_none() {
                *users.entry((p.domain, p.tip)).or_insert(0usize) += 1;
                totals[p.domain].0 += 1;
            }
            self.pending.insert(id, p);
            last = Some(id);
        }
        let count: usize = decode(input)?;
        if count != users.len() {
            return Err("missing history chains".into());
        }
        let mut last = None;
        for _ in 0..count {
            let (key, chain): ((usize, PageKey), Chain) = decode(input)?;
            if last.is_some_and(|k| k >= key)
                || users.remove(&key) != Some(chain.users)
                || chain.keys.last().is_some_and(|&tip| tip != key.1)
                || !chain.charge.is_multiple_of(size_of::<PageKey>() as u64)
                || chain.charge < std::mem::size_of_val(chain.keys.as_slice()) as u64
            {
                return Err("invalid retained history chain".into());
            }
            self.retained = self
                .retained
                .checked_add(chain.charge)
                .ok_or("history retained charge overflow")?;
            totals[key.0].1 += chain.charge;
            self.chains.insert(key, chain);
            last = Some(key);
        }
        for (h, totals) in self.store.history.iter().zip(totals) {
            if totals != (h.stats.pending_requests, h.stats.pending_bytes) {
                return Err("history pending totals mismatch".into());
            }
        }
        Ok(())
    }

    /// Outstanding IDs and whether their observation was captured read-only.
    pub fn pending_requests(&self) -> impl Iterator<Item = (I, bool)> + '_ {
        self.pending.iter().map(|(&id, p)| (id, p.prior.is_some()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode(s: &HistorySession<u64, u8>, now: Instant) -> Vec<u8> {
        s.write_migration(Vec::new(), now).unwrap()
    }

    #[test]
    fn migration_preserves_debt_cursor_recency_and_clock_phase() {
        let mut config = HistoryConfig::default();
        config.domains.insert("x".into(), Default::default());
        config.limits.ttl_seconds = 2;
        config.limits.retention_seconds = 4;
        config.limits.reclaim_budget = 1;
        let mut store = HistoryStore::<u8>::new(config.clone()).unwrap();
        let s = store.clock.start + Duration::from_nanos(500_000);
        for domain in [None, Some("x")] {
            for i in 1..=5 {
                store.publish(domain, 1, &[PageKey(i)]).unwrap();
            }
        }
        let mut a = HistorySession::new(store, 64);
        config.limits.max_scope_records = 1;
        a.retune(config, 64).unwrap();
        a.drained()
            .unwrap()
            .publish(None, 1, &[PageKey(6)])
            .unwrap();
        assert!(a.store.history[0].debt.is_some());
        a.maintain();
        assert_eq!(a.store.maintenance_cursor, 1);
        let bytes = encode(&a, s);
        let rebased = Instant::now() - Duration::from_secs(10);
        let mut b = a.read_migration(&bytes, rebased).unwrap();
        assert_eq!(encode(&b, rebased), bytes);
        assert_eq!(b.stats()[0].pages, 4);
        assert_eq!(b.store().lookup(None, 1, &[PageKey(6)]), Ok(0));
        b.maintain();
        assert_eq!(b.stats()[1].expired_pages, 1);
        assert_eq!(b.stats()[0].expired_pages, 0);
        let mut c = a.read_migration(&bytes, s).unwrap();
        for _ in 0..5 {
            a.maintain();
            c.maintain();
            assert_eq!(encode(&c, s), encode(&a, s));
        }
        assert_eq!(c.store().lookup(None, 1, &[PageKey(6)]), Ok(1));
        assert_eq!(c.store().lookup(None, 1, &[PageKey(5)]), Ok(0));
    }

    #[test]
    fn shared_blocks_keep_partition_and_branch_identity() {
        let mut config = HistoryConfig::default();
        config.limits.max_bytes = Some(1 << 20);
        let mut store = HistoryStore::new(config).unwrap();
        let base: Vec<_> = (1..=98).map(PageKey).collect();
        let mut branch = base[..66].to_vec();
        branch.extend((123..=145).map(PageKey));
        for partition in [0, 1] {
            store.publish(None, partition, &base).unwrap();
            store.publish(None, partition, &branch).unwrap();
        }
        let a = HistorySession::new(store, 64);
        let now = Instant::now();
        let bytes = encode(&a, now);
        let mut b = a.read_migration(&bytes, now).unwrap();
        assert_eq!(encode(&b, now), bytes);
        b.trim_all(0, IndexSize::default(), None);
        for path in [&base, &branch] {
            assert_eq!(b.store().lookup(None, 0, path), Ok(0));
            assert_eq!(b.store().lookup(None, 1, path), Ok(path.len() as u32));
        }
    }

    #[test]
    fn precopy_repairs_edits_and_reused_slabs_before_replaying_the_tail() {
        let mut config = HistoryConfig::default();
        config.domains.insert("extra".into(), Default::default());
        let mut store = HistoryStore::<u8>::new(config.clone()).unwrap();
        let path = |i: u128| (1..=96).map(|j| PageKey(i * 1024 + j)).collect::<Vec<_>>();
        for i in 0..9000 {
            assert!(store.publish(None, (i % 3) as u8, &path(i)).unwrap());
        }
        let mut session = HistorySession::<u64, _>::new(store, 4096);
        assert!(!session.precopy().unwrap());
        assert!(session.validate_tuning(&config).is_err());
        session.end_migration();
        assert!(session.validate_tuning(&config).is_ok());
        assert!(!session.precopy().unwrap());
        let mut branch = path(1);
        branch.truncate(43);
        branch.extend(path(30000));
        let store = session.drained().unwrap();
        store.trim(None, 0, IndexSize::default(), None).unwrap();
        assert!(store.publish(None, 1, &branch).unwrap());
        assert!(store.publish(Some("extra"), 1, &branch).unwrap());
        while !session.precopy().unwrap() {}
        let store = session.drained().unwrap();
        for i in 9100..9200 {
            assert!(store.publish(None, 0, &path(i)).unwrap());
        }
        assert!(store.publish(None, 1, &path(1)).unwrap());
        let origin = Instant::now();
        let expected = encode(&session, origin);
        let frozen = session.freeze_migration(origin).unwrap();
        assert!(session.precopy().is_err());
        assert!(
            session
                .drained()
                .unwrap()
                .publish(None, 1, &path(25000))
                .unwrap()
        );
        let bytes = frozen.encode().unwrap();
        assert!(bytes == expected);
        let staged = session.read_migration(&bytes, origin).unwrap();
        let tail = session.write_migration_tail(Vec::new(), origin).unwrap();
        let recovered = session
            .read_migration_tail(staged, origin, &tail, origin)
            .unwrap();
        assert!(encode(&recovered, origin) == encode(&session, origin));
        session.end_migration();
    }

    #[test]
    fn replayed_assignments_precede_new_writes_even_with_clock_skew() {
        let mut a = HistorySession::<u64, u8>::new(
            HistoryStore::new(HistoryConfig::default()).unwrap(),
            1024,
        );
        let origin = Instant::now() - Duration::from_secs(2);
        let base = a.begin_migration(origin).unwrap();
        let local = Instant::now();
        let staged = a.read_migration(&base, local).unwrap();
        a.drained()
            .unwrap()
            .publish(None, 1, &[PageKey(100)])
            .unwrap();
        let tail = a.write_migration_tail(Vec::new(), origin).unwrap();
        let mut b = a.read_migration_tail(staged, local, &tail, local).unwrap();
        b.drained()
            .unwrap()
            .publish(None, 1, &[PageKey(200)])
            .unwrap();
        let next = Instant::now();
        let second = b.begin_migration(next).unwrap();
        let c = b.read_migration(&second, next).unwrap();
        assert_eq!(c.store().lookup(None, 1, &[PageKey(200)]), Ok(1));
        assert_eq!(c.stats()[0].records, 2);
    }

    #[test]
    fn empty_tail_keeps_the_latest_assignment_in_the_base() {
        let mut a = HistorySession::<u64, u8>::new(
            HistoryStore::new(HistoryConfig::default()).unwrap(),
            1024,
        );
        // The owner may service an assignment after the controller samples S.
        let origin = Instant::now() - Duration::from_secs(2);
        a.drained()
            .unwrap()
            .publish(None, 1, &[PageKey(100)])
            .unwrap();
        let base = a.begin_migration(origin).unwrap();
        let local = Instant::now();
        let staged = a.read_migration(&base, local).unwrap();
        let tail = a.write_migration_tail(Vec::new(), origin).unwrap();
        let mut b = a.read_migration_tail(staged, local, &tail, local).unwrap();
        b.drained()
            .unwrap()
            .publish(None, 1, &[PageKey(200)])
            .unwrap();
        let next = Instant::now();
        let second = b.begin_migration(next).unwrap();
        let c = b.read_migration(&second, next).unwrap();
        assert_eq!(c.stats()[0].records, 2);
    }

    #[test]
    fn transaction_graph_must_agree_before_restore() {
        let store = HistoryStore::new(HistoryConfig::default()).unwrap();
        let mut a = HistorySession::new(store, 1024);
        let mut keys = Vec::with_capacity(10);
        keys.push(PageKey(42));
        a.stage(
            1,
            None,
            3,
            PromptChain {
                seed: PageKey(1),
                keys,
                prepared: true,
                max_extension_pages: 1,
            },
        )
        .unwrap();
        a.retune(HistoryConfig::default(), 8).unwrap();
        let now = Instant::now();
        let bytes = encode(&a, now);
        let mut b = a.read_migration(&bytes, now).unwrap();
        assert_eq!(b.stats()[0].pending_bytes, 160);
        assert_eq!(b.stats()[0].max_pending_bytes, 8);
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(a.read_migration(&extra, now).is_err());
        let key = (0, PageKey(42));
        a.chains.get_mut(&key).unwrap().users += 1;
        assert!(b.read_migration(&encode(&a, now), now).is_err());
        a.chains.remove(&key);
        assert!(b.read_migration(&encode(&a, now), now).is_err());
        b.commit(1);
        b.finish(1, Some(&[PageKey(43)]));
        assert_eq!(b.stats()[0].pending_bytes, 0);
        assert_eq!(b.stats()[0].pages, 2);
    }

    #[test]
    fn cumulative_tail_preserves_branching_reclamation_and_deferred_work() {
        let mut config = HistoryConfig::default();
        config.domains.insert("x".into(), Default::default());
        config.limits.max_records = 10;
        config.limits.max_scope_records = 4;
        config.limits.reclaim_budget = 1;
        let mut store = HistoryStore::new(config).unwrap();
        for i in 0..10 {
            assert!(
                store
                    .publish(None, i % 3, &[PageKey(100 + i as u128)])
                    .unwrap()
            );
        }
        let mut source = HistorySession::new(store, 1024);
        let origin = Instant::now();
        let base = source.begin_migration(origin).unwrap();
        let stamp = Instant::now();
        let first = source.write_migration_tail(Vec::new(), origin).unwrap();
        {
            let store = source.drained().unwrap();
            for i in 0..9 {
                let keys = [PageKey(1), PageKey(2), PageKey(300 + i)];
                assert!(store.observe(Some("x"), 2, &keys).unwrap().1);
            }
            store.trim(None, 0, IndexSize::default(), None).unwrap();
            store
                .extend(
                    Some("x"),
                    2,
                    &[PageKey(1), PageKey(2), PageKey(308)],
                    &[PageKey(400)],
                )
                .unwrap();
        }
        source.maintain();
        source
            .stage(
                22,
                Some("x"),
                2,
                PromptChain {
                    seed: PageKey(0),
                    keys: vec![PageKey(1)],
                    prepared: true,
                    max_extension_pages: 1,
                },
            )
            .unwrap();
        source.commit(22);
        let tail = source.write_migration_tail(Vec::new(), origin).unwrap();
        assert_ne!(tail, first);
        let staged = || source.read_migration(&base, stamp).unwrap();
        let restored = source
            .read_migration_tail(staged(), stamp, &tail, origin)
            .unwrap();
        assert_eq!(encode(&source, origin), encode(&restored, origin));
        assert!(
            source
                .read_migration_tail(staged(), stamp, &tail[..tail.len() - 1], origin)
                .is_err()
        );
        assert!(
            source
                .read_migration_tail(staged(), stamp + Duration::from_nanos(1), &tail, origin)
                .is_err()
        );
        assert!(
            source
                .read_migration_tail(staged(), stamp, &base, origin)
                .is_err()
        );
    }

    #[test]
    fn log_pressure_invalidates_only_the_attempt() {
        let store = HistoryStore::<u8>::new(HistoryConfig::default()).unwrap();
        let mut source = HistorySession::<u64, _>::new(store, 64);
        let now = Instant::now();
        source.begin_migration(now).unwrap();
        assert!(source.begin_migration(now).is_err());
        source.store.history[0].journal = Some(journal::Journal::new(source.store.clock.epoch, 1));
        let keys = [PageKey(7)];
        assert!(source.drained().unwrap().publish(None, 1, &keys).unwrap());
        assert!(source.write_migration_tail(Vec::new(), now).is_err());
        assert_eq!(source.store().lookup(None, 1, &keys), Ok(1));
        source.end_migration();
        assert!(source.write_migration_tail(Vec::new(), now).is_err());
        assert_eq!(source.begin_migration(now).unwrap(), encode(&source, now));
        assert!(source.write_migration_tail(Vec::new(), now).is_ok());
    }
}
