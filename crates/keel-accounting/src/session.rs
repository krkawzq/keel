//! Optional two-phase publishing with deduplication of pending chains.
use super::*;
mod migration;
pub use migration::FrozenHistory;

/// The last full page must identify the entire preceding path and seed.
/// For an empty chain the seed serves as the continuation key.
pub struct PromptChain {
    pub seed: PageKey,
    pub keys: Vec<PageKey>,
    pub prepared: bool,
    pub max_extension_pages: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Observation {
    pub pages: u32,
    pub continuation: Option<PageKey>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Staged,
    /// The hit was captured during staging. No chain was retained for publishing.
    ReadOnly,
    /// The existing transaction remains authoritative.
    Duplicate,
}

#[derive(Serialize, Deserialize)]
struct Chain {
    keys: Vec<PageKey>,
    charge: u64,
    users: usize,
}

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Pending<P> {
    domain: usize,
    partition: P,
    tip: PageKey,
    max_extra: usize,
    committed: bool,
    prior: Option<u32>,
}

/// One optional owner for a store and its pending observations. The caller
/// chooses the identifier lifetime and the point at which a prompt commits.
pub struct HistorySession<I, P, C = SystemClock> {
    copy: Option<(usize, Vec<keel_pages::PrefixCopy<P, u64>>)>,
    store: HistoryStore<P, C>,
    pending: HashMap<I, Pending<P>>,
    chains: HashMap<(usize, PageKey), Chain>,
    retained: u64,
    budget: u64,
}

impl<I: Copy + Eq + Hash, P: Copy + Eq + Hash, C: Clock> HistorySession<I, P, C> {
    /// Zero bytes allows only empty chains to commit.
    pub fn new(store: HistoryStore<P, C>, max_pending_bytes: usize) -> Self {
        Self {
            copy: None,
            store,
            pending: HashMap::new(),
            chains: HashMap::new(),
            retained: 0,
            budget: max_pending_bytes as u64,
        }
    }

    /// Never discard a populated domain or renumber a pending transaction.
    pub fn validate_tuning(&self, config: &HistoryConfig) -> Result<(), String> {
        config.validate()?;
        if self.copy.is_some() || self.store.history.iter().any(|h| h.journal.is_some()) {
            return Err("cannot retune during history migration".into());
        }

        if self.store.config.key_namespace != config.key_namespace {
            return Err("history key namespace cannot change".into());
        }
        if !self.store.config.domains.keys().eq(config.domains.keys()) {
            if !self.pending.is_empty() {
                return Err("drain pending history transactions before changing domains".into());
            }
            for (name, &id) in &self.store.domains {
                if !config.domains.contains_key(name)
                    && self.store.history[id].index.size().records > 0
                {
                    return Err(format!("history domain {name:?} still contains records"));
                }
            }
        }
        Ok(())
    }

    /// Keep history indexes and outstanding charges across limit edits.
    /// Maintenance amortizes reclamation after a limit is reduced.
    pub fn retune(
        &mut self,
        config: HistoryConfig,
        max_pending_bytes: usize,
    ) -> Result<(), String> {
        self.validate_tuning(&config)?;
        if !self.store.config.domains.keys().eq(config.domains.keys()) {
            // Only the per-domain index handles move. Rebuild the small global
            // eviction ordering with the new stable name-to-slot mapping.
            let store = &mut self.store;
            let mut old: HashMap<_, _> = store
                .history
                .drain(..)
                .map(|h| (h.stats.domain.clone(), h))
                .collect();
            store.domains.clear();
            store.usage = Default::default();
            store.maintenance_cursor = 0;
            let names = std::iter::once(None).chain(config.domains.keys().cloned().map(Some));
            for (id, name) in names.enumerate() {
                if let Some(ref domain) = name {
                    store.domains.insert(domain.clone(), id);
                }
                let policy = config
                    .limits
                    .resolve(name.as_ref().and_then(|d| config.domains.get(d)));
                store.history.push(History::new(name.clone(), policy));
                if let Some(h) = old.remove(&name) {
                    store.change(id, |current| *current = h);
                }
            }
        }
        for h in &mut self.store.history {
            let policy = config
                .limits
                .resolve(h.stats.domain.as_ref().and_then(|d| config.domains.get(d)));
            h.policy = policy;
            h.stats.max_pages = policy.limit.pages;
            h.stats.max_records = u64::from(policy.limit.records);
            h.stats.max_bytes = (policy.bytes != usize::MAX).then_some(policy.bytes as u64);
        }
        self.store.config = config;
        self.budget = max_pending_bytes as u64;
        Ok(())
    }

    pub fn store(&self) -> &HistoryStore<P, C> {
        &self.store
    }

    /// Obtain exclusive store access only between transactions, e.g. for export.
    pub fn drained(&mut self) -> Option<&mut HistoryStore<P, C>> {
        self.pending.is_empty().then_some(&mut self.store)
    }

    pub fn stats(&self) -> Vec<HistoryStats> {
        let mut rows = self.store.stats();
        for h in &mut rows {
            h.max_pending_bytes = self.budget;
        }
        rows
    }

    pub fn stage(
        &mut self,
        id: I,
        domain: Option<&str>,
        partition: P,
        chain: PromptChain,
    ) -> Result<Stage, UnknownDomain> {
        use std::collections::hash_map::Entry;
        let Entry::Vacant(slot) = self.pending.entry(id) else {
            return Ok(Stage::Duplicate);
        };
        let domain = self.store.domain_id(domain)?;
        let tip = chain.keys.last().copied().unwrap_or(chain.seed);
        let mut pending = Pending {
            domain,
            partition,
            tip,
            max_extra: chain.max_extension_pages,
            committed: false,
            prior: None,
        };
        let h = &mut self.store.history[domain];
        if chain.prepared {
            h.stats.prepared_chains += 1;
        } else {
            h.stats.local_chains += 1;
        }
        match self.chains.entry((domain, tip)) {
            Entry::Occupied(mut e) => e.get_mut().users += 1,
            Entry::Vacant(e) => {
                let charge = (chain.keys.capacity() * size_of::<PageKey>()) as u64;
                if charge > self.budget.saturating_sub(self.retained) {
                    pending.prior =
                        Some(h.lookup(partition, &chain.keys, self.store.clock.now_ms()));
                    pending.max_extra = 0;
                    h.stats.pressure_skips += 1;
                    slot.insert(pending);
                    return Ok(Stage::ReadOnly);
                }
                self.retained += charge;
                h.stats.pending_bytes += charge;
                e.insert(Chain {
                    keys: chain.keys,
                    charge,
                    users: 1,
                });
            }
        }
        h.stats.pending_requests += 1;
        slot.insert(pending);
        Ok(Stage::Staged)
    }

    /// Observe immediately before an attempt. A second read may see other
    /// commits until this transaction commits.
    pub fn observe(&self, id: I) -> Option<Observation> {
        let p = self.pending.get(&id)?;
        if p.committed {
            return None;
        }
        Some(Observation {
            pages: p.prior.unwrap_or_else(|| {
                self.store.history[p.domain].lookup(
                    p.partition,
                    &self.chains[&(p.domain, p.tip)].keys,
                    self.store.now(),
                )
            }),
            continuation: (p.max_extra > 0).then_some(p.tip),
        })
    }

    /// Publish at most once. Drop the retained chain immediately if the
    /// caller has no work to append.
    pub fn commit(&mut self, id: I) {
        let Some(p) = self.pending.get_mut(&id) else {
            return;
        };
        if std::mem::replace(&mut p.committed, true) {
            return;
        }
        if p.prior.is_none() {
            let chain = &self.chains[&(p.domain, p.tip)];
            self.store.assign(p.domain, p.partition, &chain.keys, None);
        }
        if p.max_extra == 0 {
            self.cancel(id);
        }
    }

    /// Release pending state without retracting an already committed path.
    pub fn cancel(&mut self, id: I) {
        if let Some(p) = self.pending.remove(&id)
            && p.prior.is_none()
        {
            let stats = &mut self.store.history[p.domain].stats;
            stats.pending_requests -= 1;
            let key = (p.domain, p.tip);
            let chain = self.chains.get_mut(&key).unwrap();
            chain.users -= 1;
            if chain.users == 0 {
                self.retained -= chain.charge;
                stats.pending_bytes -= chain.charge;
                self.chains.remove(&key);
            }
        }
    }

    /// A single owner can append in place. Overlapping continuations leave
    /// the other owners' exact prefix untouched.
    pub fn finish(&mut self, id: I, extension: Option<&[PageKey]>) {
        if let Some(p) = self.pending.get(&id)
            && p.committed
            && let Some(extra) = extension.filter(|e| !e.is_empty())
        {
            let chain = self.chains.get_mut(&(p.domain, p.tip)).unwrap();
            if extra.len() > p.max_extra {
                self.store.history[p.domain].stats.continuation_skips += 1;
            } else if chain.users == 1 {
                let split = chain.keys.len();
                chain.keys.extend_from_slice(extra);
                self.store
                    .assign(p.domain, p.partition, &chain.keys, Some(split));
            } else {
                self.store.append(p.domain, p.partition, &chain.keys, extra);
            }
        }
        self.cancel(id);
    }

    pub fn maintain(&mut self) {
        self.store.maintain();
    }
    pub fn trim(
        &mut self,
        domain: Option<&str>,
        partition: P,
        limit: IndexSize,
        ttl_ms: Option<u64>,
    ) -> Result<IndexSize, UnknownDomain> {
        self.store.trim(domain, partition, limit, ttl_ms)
    }
    pub fn trim_all(&mut self, partition: P, limit: IndexSize, ttl_ms: Option<u64>) -> IndexSize {
        self.store.trim_all(partition, limit, ttl_ms)
    }
}

#[test]
fn tuning_preserves_history_and_outstanding_charges() {
    let mut config = HistoryConfig::default();
    config.domains.insert("z".into(), DomainLimits::default());
    let mut store = HistoryStore::new(config.clone()).unwrap();
    let keys = [PageKey(7)];
    assert!(store.publish(Some("z"), 0u8, &keys).unwrap());
    let mut session = HistorySession::new(store, 64);
    let chain = |key| PromptChain {
        seed: PageKey(0),
        keys: vec![PageKey(key)],
        prepared: true,
        max_extension_pages: 0,
    };
    assert_eq!(
        session.stage(1, Some("z"), 0, chain(7)).unwrap(),
        Stage::Staged
    );
    session.retune(config.clone(), 1).unwrap();
    assert_eq!(
        session.stage(2, Some("z"), 0, chain(8)).unwrap(),
        Stage::ReadOnly
    );
    config.domains.insert("a".into(), DomainLimits::default());
    assert!(session.retune(config.clone(), 64).is_err());
    session.cancel(1);
    session.cancel(2);
    session.retune(config.clone(), 64).unwrap();
    assert_eq!(session.store().lookup(Some("z"), 0, &keys), Ok(1));
    assert_eq!(session.store().lookup(Some("a"), 0, &keys), Ok(0));
    config.domains.remove("z");
    assert!(session.retune(config, 64).is_err());
    session.maintain();
    assert_eq!(session.store().lookup(Some("z"), 0, &keys), Ok(1));
}
