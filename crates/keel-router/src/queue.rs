//! Post-preprocessing Prefill queue and Tier-bucketed Decode handoff queue with indexed cancellation
//! and bounded memory accounting.

use keel_observability as obs;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::cache::PrefixQueryResult;
use crate::cluster::StagingGrant;
use crate::ids::{CacheDomain, HandoffDesc, PageKey, PinId, PreprocessedJob, ReqId, TierId};

/// References only. The owning job stays in the phase queue or movement ledger.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    Fresh(ReqId),
    Handoff(ReqId),
    Resume(ResumeRef),
}

impl Work {
    pub fn id(self) -> ReqId {
        match self {
            Self::Fresh(id) | Self::Handoff(id) => id,
            Self::Resume(r) => r.req,
        }
    }
}

impl PrefillQueueEntry {
    pub fn work(&self) -> Work {
        Work::Fresh(self.job.req_id)
    }
}

impl DecodeQueueEntry {
    pub fn work(&self) -> Work {
        Work::Handoff(self.job.req_id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ResumeRef {
    pub unbounded: bool,
    pub deadline: Instant,
    pub arrival: Instant,
    pub req: ReqId,
    pub owner_epoch: u64,
    pub move_id: u64,
}

#[derive(Default)]
pub(crate) struct Continuations {
    ready: BTreeMap<(bool, TierId), BTreeSet<ResumeRef>>,
    pub waits: WaitIndex,
}

impl Continuations {
    pub fn push(&mut self, prompt: bool, tier: TierId, r: ResumeRef) {
        self.ready.entry((prompt, tier)).or_default().insert(r);
    }

    pub fn remove(&mut self, prompt: bool, tier: &TierId, r: ResumeRef) {
        let key = (prompt, tier.clone());
        if let Some(set) = self.ready.get_mut(&key) {
            set.remove(&r);
            if set.is_empty() {
                self.ready.remove(&key);
            }
        }
    }

    pub fn candidates(&self, prompt: bool) -> impl Iterator<Item = Work> + '_ {
        self.ready
            .iter()
            .filter(move |((p, _), _)| *p == prompt)
            .flat_map(|(_, lane)| lane.iter().copied().map(Work::Resume))
    }
}

/// Queue time follows the request across phases and pre-publication retries.
/// A deadline can precede the FIFO head when the request already waited elsewhere.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct WaitIndex {
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    stamps: HashMap<ReqId, WaitStamp>,
    #[serde(skip)]
    deadlines: BTreeSet<(Instant, ReqId)>,
}

/// A placement blocker observed at the policy or live allocation boundary.
#[derive(Clone, Copy)]
#[repr(u8)]
pub enum QueueBlock {
    NoRoute = 1,
    Capacity,
    Quota,
    Handoff,
    DecodeCapacity,
    Workspace,
    Prefix,
    PrefixWriter,
    GatherBudget,
    Placement,
    Vision,
    PrefillPages,
    PageHold,
}

impl QueueBlock {
    fn name(self) -> &'static str {
        match self {
            Self::NoRoute => "no_route",
            Self::Capacity => "prefill_capacity",
            Self::Quota => "tier_quota",
            Self::Handoff => "handoff_window",
            Self::DecodeCapacity => "decode_capacity",
            Self::Workspace => "kv_workspace",
            Self::Prefix => "prefix_unavailable",
            Self::PrefixWriter => "prefix_writer",
            Self::GatherBudget => "gather_budget",
            Self::Placement => "placement",
            Self::Vision => "vision_capacity",
            Self::PrefillPages => "prefill_pages",
            Self::PageHold => "prefill_page_hold",
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct WaitStamp {
    // Read-only policy views may update diagnostics without borrowing the
    // scheduler mutably. Each fresh attempt gets fresh suppression state.
    last_block: AtomicU8,
    proposed: AtomicBool,
    evaluated: AtomicBool,
    #[serde(with = "crate::router::migrate_work::clock")]
    started: Instant,
    prior: Duration,
    #[serde(with = "crate::router::migrate_work::optional_clock")]
    deadline: Option<Instant>,
}

impl WaitStamp {
    fn transition(&self, reason: QueueBlock) -> bool {
        let code = reason as u8;
        if self.last_block.load(Relaxed) == code {
            return false;
        }
        self.last_block.store(code, Relaxed);
        true
    }
}

impl WaitIndex {
    pub(crate) fn blocked(&self, id: ReqId, stage: &'static str, reason: QueueBlock) {
        self.blocked_with_pages(id, stage, reason, None);
    }

    fn blocked_with_pages(
        &self,
        id: ReqId,
        stage: &'static str,
        reason: QueueBlock,
        pages: Option<(crate::ReplicaId, u32, u32)>,
    ) {
        if let Some(stamp) = self.stamps.get(&id)
            && stamp.transition(reason)
            && obs::enabled()
        {
            obs::count("router_queue_block_transitions_total", 1);
            if matches!(reason, QueueBlock::Vision) {
                obs::count("router_vision_capacity_blocks_total", 1);
            }
            let mut event = obs::Event::new("router", "router.blocked")
                .req(id.0)
                .label("stage", stage)
                .label("blocked_reason", reason.name())
                .duration(
                    "cumulative_wait_us",
                    stamp.prior.saturating_add(stamp.started.elapsed()),
                );
            if let Some((replica, required, available)) = pages {
                event = event
                    .num("candidate_replica", replica.0.into())
                    .num("required_pages", required.into())
                    .num("available_pages", available.into());
            }
            event.emit();
        }
    }

    pub(crate) fn enter(
        &mut self,
        id: ReqId,
        at: Instant,
        spent: Duration,
        limit: Option<Duration>,
    ) {
        self.remove(id);
        let deadline = limit.and_then(|t| at.checked_add(t.saturating_sub(spent)));
        if let Some(end) = deadline {
            self.deadlines.insert((end, id));
        }
        self.stamps.insert(
            id,
            WaitStamp {
                last_block: AtomicU8::new(0),
                proposed: AtomicBool::new(false),
                evaluated: AtomicBool::new(false),
                started: at,
                prior: spent,
                deadline,
            },
        );
    }

    fn remove(&mut self, id: ReqId) -> Option<WaitStamp> {
        let stamp = self.stamps.remove(&id)?;
        if let Some(end) = stamp.deadline {
            self.deadlines.remove(&(end, id));
        }
        Some(stamp)
    }

    pub(crate) fn arrival(&self, id: ReqId) -> Option<Instant> {
        self.stamps
            .get(&id)
            .map(|s| s.started.checked_sub(s.prior).unwrap_or(s.started))
    }

    pub(crate) fn leave(&mut self, id: ReqId) -> Option<Duration> {
        let stamp = self.remove(id)?;
        Some(stamp.prior.saturating_add(stamp.started.elapsed()))
    }

    pub(crate) fn contains(&self, id: ReqId) -> bool {
        self.stamps.contains_key(&id)
    }

    pub(crate) fn overdue(&self, id: ReqId, now: Instant) -> bool {
        self.stamps
            .get(&id)
            .and_then(|s| s.deadline)
            .is_some_and(|end| end <= now)
    }

    pub(crate) fn elapsed(&self, id: ReqId, now: Instant) -> Option<(Duration, Duration)> {
        let stamp = self.stamps.get(&id)?;
        let stage = now.saturating_duration_since(stamp.started);
        Some((stage, stamp.prior.saturating_add(stage)))
    }

    pub(crate) fn prior(&self, id: ReqId) -> Duration {
        self.stamps.get(&id).map_or(Duration::ZERO, |s| s.prior)
    }

    pub(crate) fn deadline(&self, id: ReqId) -> Option<Instant> {
        self.stamps.get(&id)?.deadline
    }

    pub(crate) fn next(&self) -> Option<Instant> {
        self.deadlines.first().map(|v| v.0)
    }

    pub(crate) fn expired_limited(&self, now: Instant, limit: usize) -> Vec<ReqId> {
        self.deadlines
            .iter()
            .take(limit)
            .take_while(|(end, _)| *end <= now)
            .map(|(_, id)| *id)
            .collect()
    }
}

pub(crate) type ReplicaPools = std::sync::Arc<[(crate::ReplicaId, crate::PoolId)]>;

#[derive(Debug)]
pub struct CachedPrefillPrefix {
    pub(crate) epoch: (u64, u64),
    pub prefix_hit: PrefixQueryResult,
    pub(crate) pools: ReplicaPools,
    pub(crate) local_hits: Vec<(crate::ReplicaId, u32)>,
}

impl CachedPrefillPrefix {
    /// The caller supplies the same domain used for epoch validation.
    pub fn local_hits_for(
        &self,
        domain: &CacheDomain,
        replicas: &[&crate::ReplicaState],
    ) -> Option<&[(crate::ReplicaId, u32)]> {
        (self.local_hits.len() == replicas.len()
            && self
                .pools
                .iter()
                .copied()
                .eq(replicas.iter().map(|r| (r.id, r.workspace_pool)))
            && replicas.iter().all(|r| &r.domain == domain))
        .then_some(&self.local_hits)
    }

    pub(crate) fn resident(&self, replica: &crate::ReplicaState) -> Option<u32> {
        self.pools
            .iter()
            .zip(&self.local_hits)
            .find(|(pair, _)| **pair == (replica.id, replica.workspace_pool))
            .map(|(_, hit)| hit.1)
    }
}

#[derive(Debug)]
pub(crate) struct CachedWorkspacePrefixes {
    pub(crate) epoch: (u64, u64),
    pub(crate) sealed: usize,
    pub(crate) pools: Vec<(crate::ReplicaId, crate::PoolId)>,
    pub(crate) local_hits: Vec<(crate::ReplicaId, u32)>,
}

/// Entry waiting in the shared Prefill queue after preprocessing has completed.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct PrefillQueueEntry {
    pub vision: Option<std::sync::Arc<crate::vision::VisionDemand>>,
    /// A transient import failure makes the next attempt independent of remote KV.
    pub local_prefix_only: bool,
    pub checkpoint_scope: Option<u128>,
    pub job: PreprocessedJob,
    #[serde(with = "crate::router::migrate_work::clock")]
    pub enqueued_at: Instant,
    pub prefix_hit: PrefixQueryResult,
    pub approx_bytes: usize,
    pub pin: Option<PinId>,
    pub pinned_pages: u32,
    #[serde(with = "crate::router::migrate_work::optional_clock")]
    pub pinned_at: Option<Instant>,
}

/// Protected capacity is never loaned. All remaining capacity is shared
/// subject to each tier's ceiling. A pin miss must not reject the request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct QueueQuota {
    pub reserve_requests: usize,
    pub max_requests: Option<usize>,
    pub reserve_bytes: usize,
    pub max_bytes: Option<usize>,
    pub reserve_pin_pages: u64,
    pub max_pin_pages: Option<u64>,
}

impl QueueQuota {
    pub fn validate(&self) -> Result<(), String> {
        if self.max_requests.is_some_and(|n| n < self.reserve_requests)
            || self.max_bytes.is_some_and(|n| n < self.reserve_bytes)
            || self
                .max_pin_pages
                .is_some_and(|n| n < self.reserve_pin_pages)
        {
            return Err("queue reserve exceeds its tier ceiling".into());
        }
        Ok(())
    }

    pub fn validate_pool<'a>(
        tiers: impl IntoIterator<Item = &'a Self>,
        config: &crate::RouterConfig,
    ) -> Result<(), String> {
        let mut requests = config.max_prefill_queue_requests;
        let mut bytes = config.max_prefill_queue_bytes;
        let mut pins = config.max_pinned_queue_pages;
        for tier in tiers {
            tier.validate()?;
            requests = requests
                .checked_sub(tier.reserve_requests)
                .ok_or("reserved requests exceed queue capacity")?;
            bytes = bytes
                .checked_sub(tier.reserve_bytes)
                .ok_or("reserved bytes exceed queue memory capacity")?;
            pins = pins
                .checked_sub(tier.reserve_pin_pages)
                .ok_or("reserved pins exceed queue pin capacity")?;
        }
        Ok(())
    }
}

#[derive(Default)]
struct TierQueue {
    order: BTreeSet<(u64, ReqId)>,
    bytes: usize,
    pins: u64,
}

/// Error returned when a job cannot be admitted to [`PrefillQueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum PrefillQueueError {
    #[error("duplicate request id")]
    DuplicateRequest,
    #[error("prefill queue request limit reached")]
    RequestLimitReached,
    #[error("prefill queue memory budget exceeded")]
    MemoryBudgetExceeded,
    #[error("tier queue request budget exhausted")]
    TierRequests,
    #[error("tier queue memory budget exhausted")]
    TierBytes,
}

/// An ID can be requeued before its old FIFO tombstone reaches the head.
type Stamp = (ReqId, u64);

/// Alternate key chains share one prompt. Exactly one namespace is visible
/// to the policy and to the lease allocator at a time.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(crate) struct PrefixViews {
    others: Vec<(CacheDomain, Vec<PageKey>)>,
    remaining: usize,
    replacement_budget: usize,
}

fn namespace_bytes(domain: &CacheDomain, capacity: usize) -> usize {
    capacity * size_of::<PageKey>()
        + size_of_val(domain.kinds.as_slice())
        + domain.kinds.iter().map(|k| k.0.len()).sum::<usize>()
}

fn entry_bytes(job: &PreprocessedJob) -> usize {
    job.approx_bytes()
        .saturating_add(job.media_spans.len() * size_of::<([u8; 16], u32)>())
}

fn active_namespace_bytes(job: &PreprocessedJob) -> usize {
    job.cache_domain
        .as_ref()
        .map_or(job.page_keys.capacity() * size_of::<PageKey>(), |domain| {
            namespace_bytes(domain, job.page_keys.capacity())
        })
}

fn full_pages(tokens: usize, domain: &CacheDomain) -> Option<usize> {
    tokens.checked_div(domain.page_tokens as usize)
}

#[test]
fn full_page_count_requires_a_known_page_width() {
    let mut domain = CacheDomain {
        cache_compat: 0,
        page_tokens: 0,
        kinds: vec![],
    };
    assert_eq!(full_pages(1 << 20, &domain), None);
    domain.page_tokens = 64;
    assert_eq!(full_pages((1 << 20) + 1, &domain), Some(16384));
}

impl PrefixViews {
    pub(crate) fn can_bind(&self, job: &PreprocessedJob, domain: &CacheDomain) -> bool {
        let Some(count) = full_pages(job.tokens.len(), domain) else {
            return false;
        };
        if job.cache_domain.as_ref() == Some(domain) {
            return active_namespace_bytes(job) <= self.replacement_budget;
        }
        let capacity = self
            .others
            .iter()
            .find(|(d, _)| d == domain)
            .map_or(count, |(_, keys)| keys.capacity());
        namespace_bytes(domain, capacity) <= self.replacement_budget
    }

    /// An estimate can treat an uncached domain as cold under pressure.
    /// Derive its actual chain before changing the namespace.
    pub(crate) fn keys<'a>(
        &'a mut self,
        job: &'a PreprocessedJob,
        domain: &CacheDomain,
    ) -> &'a [PageKey] {
        if job.cache_domain.as_ref() == Some(domain) {
            return &job.page_keys;
        }
        if let Some(index) = self.others.iter().position(|(d, _)| d == domain) {
            return &self.others[index].1;
        }
        let Some(count) = full_pages(job.tokens.len(), domain) else {
            return &[];
        };
        let bytes = size_of::<(CacheDomain, Vec<PageKey>)>() + namespace_bytes(domain, count);
        if bytes > self.remaining {
            return &[];
        }
        self.remaining -= bytes;
        let mut keys = Vec::with_capacity(count);
        job.keys_for(domain, &mut keys);
        self.others.push((domain.clone(), keys));
        &self.others.last().unwrap().1
    }

    pub(crate) fn select(&mut self, job: &mut PreprocessedJob, domain: &CacheDomain) {
        if job.cache_domain.as_ref() == Some(domain) {
            return;
        }
        let (next, keys) = match self.others.iter().position(|(d, _)| d == domain) {
            Some(index) => self.others.swap_remove(index),
            None => {
                let mut keys = Vec::new();
                job.keys_for(domain, &mut keys);
                (domain.clone(), keys)
            }
        };
        let previous = std::mem::replace(&mut job.page_keys, keys);
        if let Some(old) = job.cache_domain.replace(next) {
            self.others.push((old, previous));
        }
    }

    fn bytes(&self) -> usize {
        self.others.capacity() * size_of::<(CacheDomain, Vec<PageKey>)>()
            + self
                .others
                .iter()
                .map(|(domain, keys)| namespace_bytes(domain, keys.capacity()))
                .sum::<usize>()
    }
}

/// Queue of fully preprocessed requests waiting for a Prefill replica.
/// Enforces global count/memory limits and indexes pending requests by ID and soft pins by expiration.
#[derive(serde::Serialize, serde::Deserialize)]
pub struct PrefillQueue {
    pub(crate) waits: WaitIndex,
    max_requests: usize,
    max_bytes: usize,
    #[serde(skip)]
    total_bytes: usize,
    #[serde(skip)]
    usage_bytes: usize,
    #[serde(skip)]
    pinned_pages: u64,
    #[serde(skip)]
    pins: BTreeSet<(Instant, ReqId)>,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    entries: HashMap<ReqId, (u64, PrefillQueueEntry)>,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    views: HashMap<ReqId, PrefixViews>,
    uniform: bool,
    projection_cursor: u64,
    projection_tail: Option<u64>,
    projection_changed: bool,
    capacity_through: Option<u64>,
    capacity_pending: Vec<Stamp>,
    order: VecDeque<Stamp>,
    #[serde(skip)]
    groups: BTreeMap<TierId, TierQueue>,
    #[serde(skip)]
    prefix_cache: HashMap<ReqId, CachedPrefillPrefix>,
    pub(crate) quotas: BTreeMap<TierId, QueueQuota>,
    epoch: u64,
}

impl PrefillQueue {
    /// A job without a placement attempt can still need a missing producer.
    /// Track the latest blocker independently of diagnostic event sampling.
    pub fn may_wait_for_prefill(&self, id: ReqId) -> bool {
        self.waits.stamps.get(&id).is_some_and(|stamp| {
            let code = stamp.last_block.load(Relaxed);
            code == 0
                || code == QueueBlock::Capacity as u8
                || code == QueueBlock::Vision as u8
                || code == QueueBlock::PrefillPages as u8
                || code == QueueBlock::PageHold as u8
                || code == QueueBlock::NoRoute as u8
        })
    }

    /// Suppress repeated evaluations of the same blocker until the reason changes.
    pub fn observe_block(&self, id: ReqId, reason: QueueBlock) {
        self.waits.blocked(id, "prefill_queue", reason);
    }

    pub fn observe_page_block(
        &self,
        id: ReqId,
        replica: crate::ReplicaId,
        required: u32,
        available: u32,
    ) {
        self.waits.blocked_with_pages(
            id,
            "prefill_queue",
            QueueBlock::PrefillPages,
            Some((replica, required, available)),
        );
    }

    /// Record the selected cost once per visit. Only sampled visits enumerate candidates.
    pub fn first_proposal(&self, id: ReqId) -> bool {
        obs::enabled()
            && self
                .waits
                .stamps
                .get(&id)
                .is_some_and(|s| !s.evaluated.load(Relaxed) && !s.evaluated.swap(true, Relaxed))
    }
    pub fn first_selection(&self, id: ReqId) -> bool {
        if !obs::enabled() {
            return false;
        }
        let Some(stamp) = self.waits.stamps.get(&id) else {
            return false;
        };
        if stamp.proposed.load(Relaxed) {
            return false;
        }
        stamp.proposed.store(true, Relaxed);
        true
    }

    pub(crate) fn set_limits(&mut self, requests: usize, bytes: usize) {
        self.max_requests = requests;
        self.max_bytes = bytes;
    }

    pub fn prior_wait(&self, id: ReqId) -> Duration {
        self.waits.prior(id)
    }

    pub fn new(max_requests: usize, max_bytes: usize) -> Self {
        Self {
            waits: WaitIndex::default(),
            max_requests,
            max_bytes,
            total_bytes: 0,
            usage_bytes: 0,
            pinned_pages: 0,
            pins: BTreeSet::new(),
            entries: HashMap::new(),
            views: HashMap::new(),
            uniform: true,
            projection_cursor: 0,
            projection_tail: None,
            projection_changed: false,
            capacity_through: None,
            capacity_pending: Vec::new(),
            order: VecDeque::new(),
            groups: BTreeMap::new(),
            prefix_cache: HashMap::new(),
            quotas: BTreeMap::new(),
            epoch: 0,
        }
    }

    pub fn push(
        &mut self,
        job: PreprocessedJob,
        prefix_hit: PrefixQueryResult,
    ) -> Result<(), PrefillQueueError> {
        self.try_push(job, prefix_hit).map_err(|(error, _)| error)
    }

    fn check_quota(&self, tier: &TierId, bytes: usize) -> Result<(), PrefillQueueError> {
        if self.quotas.is_empty() {
            return Ok(());
        }
        let mut free = self.max_requests.saturating_sub(self.len());
        let mut available = self.max_bytes.saturating_sub(self.total_bytes);
        for (id, q) in &self.quotas {
            let used = self.groups.get(id);
            if id == tier {
                if q.max_requests
                    .is_some_and(|n| used.map_or(0, |g| g.order.len()) >= n)
                {
                    return Err(PrefillQueueError::TierRequests);
                }
                if q.max_bytes
                    .is_some_and(|n| bytes > n.saturating_sub(used.map_or(0, |g| g.bytes)))
                {
                    return Err(PrefillQueueError::TierBytes);
                }
            } else {
                free = free.saturating_sub(
                    q.reserve_requests
                        .saturating_sub(used.map_or(0, |g| g.order.len())),
                );
                available = available
                    .saturating_sub(q.reserve_bytes.saturating_sub(used.map_or(0, |g| g.bytes)));
            }
        }
        if free == 0 {
            return Err(PrefillQueueError::TierRequests);
        }
        if bytes > available {
            return Err(PrefillQueueError::TierBytes);
        }
        Ok(())
    }

    pub(crate) fn can_pin(&self, tier: &TierId, pages: u32, cap: u64) -> bool {
        let mut available = cap.saturating_sub(self.pinned_pages);
        for (id, q) in &self.quotas {
            let used = self.groups.get(id).map_or(0, |g| g.pins);
            if id == tier {
                if q.max_pin_pages
                    .is_some_and(|n| u64::from(pages) > n.saturating_sub(used))
                {
                    return false;
                }
            } else {
                available = available.saturating_sub(q.reserve_pin_pages.saturating_sub(used));
            }
        }
        u64::from(pages) <= available
    }

    pub(crate) fn try_push(
        &mut self,
        job: PreprocessedJob,
        prefix_hit: PrefixQueryResult,
    ) -> Result<(), (PrefillQueueError, Box<PreprocessedJob>)> {
        let req_id = job.req_id;
        let bytes = entry_bytes(&job);
        if self.entries.contains_key(&req_id) {
            return Err((PrefillQueueError::DuplicateRequest, Box::new(job)));
        }
        if self.entries.len() >= self.max_requests {
            return Err((PrefillQueueError::RequestLimitReached, Box::new(job)));
        }
        if bytes > self.max_bytes.saturating_sub(self.total_bytes) {
            return Err((PrefillQueueError::MemoryBudgetExceeded, Box::new(job)));
        }
        if let Err(error) = self.check_quota(&job.tier, bytes) {
            return Err((error, Box::new(job)));
        }
        // A reporting optimization may use up to an additional eighth of
        // the queue budget. Discard it on pressure and compute at staging.
        let mut job = job;
        let prepared = job.usage_keys.capacity() * size_of::<crate::PageKey>();
        if prepared > (self.max_bytes / 8).saturating_sub(self.usage_bytes) {
            job.usage_keys = Vec::new();
            job.usage_seed = None;
        } else {
            self.usage_bytes += prepared;
        }
        if self.is_empty() {
            self.projection_tail = None;
            self.projection_cursor = 0;
            self.projection_changed = false;
            self.resume_placement();
            self.uniform = true;
        } else if self.uniform {
            let uniform = self
                .iter_fifo()
                .next()
                .is_some_and(|e| e.job.cache_domain == job.cache_domain);
            self.uniform = uniform;
        }
        self.total_bytes += bytes;
        self.epoch = self.epoch.wrapping_add(1);
        let group = self.groups.entry(job.tier.clone()).or_default();
        group.order.insert((self.epoch, req_id));
        group.bytes += bytes;
        self.entries.insert(
            req_id,
            (
                self.epoch,
                PrefillQueueEntry {
                    vision: crate::vision::VisionDemand::new(req_id, &job.media_spans),
                    local_prefix_only: false,
                    checkpoint_scope: None,
                    job,
                    enqueued_at: Instant::now(),
                    prefix_hit,
                    approx_bytes: bytes,
                    pin: None,
                    pinned_pages: 0,
                    pinned_at: None,
                },
            ),
        );
        self.order.push_back((req_id, self.epoch));
        Ok(())
    }

    /// Removes and returns a queued request (for dispatch or cancellation), immediately freeing
    /// its memory budget.
    pub fn remove(&mut self, req_id: ReqId) -> Option<PrefillQueueEntry> {
        let entry = self.take_for_dispatch(req_id)?;
        self.waits.remove(req_id);
        Some(entry)
    }

    /// Return queue capacity immediately. Keep the original deadline until
    /// the destination accepts RUN_PREFILL, including Link backpressure.
    pub(crate) fn take_for_dispatch(&mut self, req_id: ReqId) -> Option<PrefillQueueEntry> {
        let (epoch, entry) = self.entries.remove(&req_id)?;
        self.views.remove(&req_id);
        self.prefix_cache.remove(&req_id);
        if let Some(group) = self.groups.get_mut(&entry.job.tier) {
            group.order.remove(&(epoch, req_id));
            group.bytes -= entry.approx_bytes;
            group.pins -= u64::from(entry.pinned_pages);
            if group.order.is_empty() {
                self.groups.remove(&entry.job.tier);
            }
        }
        self.total_bytes = self.total_bytes.saturating_sub(entry.approx_bytes);
        self.usage_bytes -= entry.job.usage_keys.capacity() * size_of::<crate::PageKey>();
        self.pinned_pages = self
            .pinned_pages
            .saturating_sub(u64::from(entry.pinned_pages));
        if let Some(at) = entry.pinned_at {
            self.pins.remove(&(at, req_id));
        }
        self.compact_head();
        Some(entry)
    }

    pub(crate) fn aligned_with(&self, domain: &CacheDomain) -> bool {
        self.uniform
            && self
                .iter_fifo()
                .next()
                .is_some_and(|e| e.job.cache_domain.as_ref() == Some(domain))
    }

    /// Consecutive saturated turns leave previous capacity blockers unchanged.
    /// Enqueue stamps distinguish a retry from a cancelled visit with the same ID.
    pub(crate) fn observe_saturation(
        &mut self,
        cutoff: u64,
        mut preparing: impl FnMut(ReqId) -> bool,
        mut retiring: impl FnMut(ReqId) -> bool,
    ) {
        let mut pending = |&(id, epoch): &Stamp| {
            let Some((live, e)) = self.entries.get(&id) else {
                return false;
            };
            if *live != epoch {
                return false;
            }
            // Binding and vision release schedule their own rechecks.
            if e.job.cache_domain.is_none() || preparing(id) {
                return false;
            }
            if retiring(id) {
                return true;
            }
            self.waits
                .blocked(id, "prefill_queue", QueueBlock::Capacity);
            false
        };
        self.capacity_pending.retain(&mut pending);
        if self.capacity_through == Some(cutoff) {
            return;
        }
        let start = self.capacity_through.map_or(0, |through| {
            self.order
                .partition_point(|&(_, epoch)| through.wrapping_sub(epoch) < 1 << 63)
        });
        for stamp @ &(_, epoch) in self.order.range(start..) {
            if cutoff.wrapping_sub(epoch) >= 1 << 63 {
                break;
            }
            if pending(stamp) {
                self.capacity_pending.push(*stamp);
            }
        }
        self.capacity_through = Some(cutoff);
    }

    pub(crate) fn recheck_capacity(&mut self, id: ReqId) {
        if let Some(end) = self.capacity_through
            && let Some(&(epoch, _)) = self.entries.get(&id)
            && end.wrapping_sub(epoch) < 1 << 63
        {
            self.capacity_pending.push((id, epoch));
        }
    }

    pub(crate) fn resume_placement(&mut self) {
        self.capacity_through = None;
        self.capacity_pending.clear();
    }

    pub(crate) fn mark_projection_changed(&mut self) {
        self.projection_changed |= self.projection_tail.is_some();
    }

    /// Bound slow-path work even when thousands of requests await the same
    /// capacity signal. Enqueue stamps survive cancellation and compaction.
    pub(crate) fn projection_slice(
        &mut self,
        cutoff: u64,
        single: Option<&CacheDomain>,
        needs_projection: impl Fn(&PrefillQueueEntry) -> bool,
    ) -> (Vec<ReqId>, bool) {
        const SLICE: usize = 64;
        let mut ids = Vec::new();
        let tail = *self.projection_tail.get_or_insert(cutoff);
        // Only a complete, unsliced queue visit can establish alignment.
        let mut aligned = single.is_some()
            && self.projection_cursor == 0
            && tail == self.epoch
            && cutoff == self.epoch;
        let pivot = self
            .order
            .partition_point(|&(_, epoch)| self.projection_cursor.wrapping_sub(epoch) < 1 << 63);
        for &(id, epoch) in self.order.range(pivot..) {
            if tail.wrapping_sub(epoch) >= 1 << 63 || cutoff.wrapping_sub(epoch) >= 1 << 63 {
                break;
            }
            if let Some((live, e)) = self.entries.get(&id)
                && *live == epoch
            {
                if single.is_some() && e.job.cache_domain.as_ref() == single {
                    continue;
                }
                aligned = false;
                if !needs_projection(e) {
                    continue;
                }
                ids.push(id);
                if ids.len() == SLICE && epoch != tail {
                    self.projection_cursor = epoch;
                    return (ids, true);
                }
            }
        }
        self.uniform |= aligned;
        self.projection_cursor = 0;
        self.projection_tail = None;
        // An event may have opened a route behind the cursor. Finish the
        // fixed tail before revisiting it so arrivals cannot starve the tail.
        (ids, std::mem::take(&mut self.projection_changed))
    }

    /// A queue entry can grow only into unreserved bytes. Request quotas
    /// and enqueue order remain untouched throughout a re-selection.
    fn spare_bytes(&self, tier: &TierId) -> usize {
        let mut available = self.max_bytes.saturating_sub(self.total_bytes);
        for (id, quota) in &self.quotas {
            if id != tier {
                let used = self.groups.get(id).map_or(0, |g| g.bytes);
                available = available.saturating_sub(quota.reserve_bytes.saturating_sub(used));
            }
        }
        if let Some(cap) = self.quotas.get(tier).and_then(|q| q.max_bytes) {
            available =
                available.min(cap.saturating_sub(self.groups.get(tier).map_or(0, |g| g.bytes)));
        }
        available
    }

    pub(crate) fn new_views(&self, job: &PreprocessedJob) -> PrefixViews {
        let remaining = self.spare_bytes(&job.tier);
        let request = entry_bytes(job).saturating_sub(active_namespace_bytes(job));
        PrefixViews {
            remaining,
            replacement_budget: remaining.saturating_sub(request),
            ..Default::default()
        }
    }

    pub(crate) fn take_views(&mut self, id: ReqId) -> PrefixViews {
        let mut views = self.views.remove(&id).unwrap_or_default();
        let bytes = views.bytes();
        let (_, e) = self.entries.get_mut(&id).expect("queued namespace");
        e.approx_bytes -= bytes;
        self.total_bytes -= bytes;
        self.groups.get_mut(&e.job.tier).unwrap().bytes -= bytes;
        let job = &self.get(id).unwrap().job;
        views.remaining = self.spare_bytes(&job.tier).saturating_sub(bytes);
        views.replacement_budget = self
            .spare_bytes(&job.tier)
            .saturating_add(active_namespace_bytes(job));
        views
    }

    pub(crate) fn bind_views(
        &mut self,
        id: ReqId,
        mut views: PrefixViews,
        choice: Option<(&CacheDomain, PrefixQueryResult)>,
    ) -> Option<PinId> {
        let e = self.get(id).expect("queued namespace");
        let spare = self.spare_bytes(&e.job.tier);
        let mut released = None;
        if let Some((domain, hit)) = choice
            && domain.page_tokens != 0
            && e.job.cache_domain.as_ref() != Some(domain)
        {
            let previous = active_namespace_bytes(&e.job);
            if e.job.cache_domain.is_none() {
                self.recheck_capacity(id);
            }
            self.uniform = self.len() == 1;
            released = self.clear_pin(id);
            let (_, e) = self.entries.get_mut(&id).unwrap();
            self.prefix_cache.remove(&id);
            views.select(&mut e.job, domain);
            let next = active_namespace_bytes(&e.job);
            debug_assert!(next <= previous.saturating_add(spare));
            e.prefix_hit = hit;
            self.total_bytes = self.total_bytes - previous + next;
            e.approx_bytes = e.approx_bytes - previous + next;
            let g = self.groups.get_mut(&e.job.tier).unwrap();
            g.bytes = g.bytes - previous + next;
        }
        if !views.others.is_empty() {
            views.others.shrink_to_fit();
            let bytes = views.bytes();
            if bytes <= self.spare_bytes(&self.get(id).unwrap().job.tier) {
                let (_, e) = self.entries.get_mut(&id).unwrap();
                self.total_bytes += bytes;
                e.approx_bytes += bytes;
                self.groups.get_mut(&e.job.tier).unwrap().bytes += bytes;
                self.views.insert(id, views);
            }
        }
        released
    }

    pub(crate) fn restrict_to_local_prefix(&mut self, id: ReqId) {
        if let Some((_, entry)) = self.entries.get_mut(&id) {
            entry.local_prefix_only = true;
        }
    }

    pub(crate) fn authorize_checkpoints(&mut self, req_id: ReqId, scope: u128) {
        if let Some((_, entry)) = self.entries.get_mut(&req_id) {
            entry.checkpoint_scope = Some(scope);
        }
    }

    pub fn set_pin(&mut self, req_id: ReqId, pin: PinId, pages: u32, now: Instant) {
        if let Some((_, e)) = self.entries.get_mut(&req_id) {
            self.pinned_pages = self.pinned_pages.saturating_sub(u64::from(e.pinned_pages));
            let group = self.groups.get_mut(&e.job.tier).expect("queued tier");
            group.pins = group.pins - u64::from(e.pinned_pages) + u64::from(pages);
            e.pin = Some(pin);
            e.pinned_pages = pages;
            if let Some(at) = e.pinned_at.replace(now) {
                self.pins.remove(&(at, req_id));
            }
            self.pins.insert((now, req_id));
            self.pinned_pages = self.pinned_pages.saturating_add(u64::from(pages));
        }
    }

    pub fn clear_pin(&mut self, req_id: ReqId) -> Option<PinId> {
        let (_, e) = self.entries.get_mut(&req_id)?;
        let pin = e.pin.take()?;
        self.pinned_pages = self.pinned_pages.saturating_sub(u64::from(e.pinned_pages));
        self.groups.get_mut(&e.job.tier).expect("queued tier").pins -= u64::from(e.pinned_pages);
        e.pinned_pages = 0;
        if let Some(at) = e.pinned_at.take() {
            self.pins.remove(&(at, req_id));
        }
        Some(pin)
    }

    pub fn expired_pin_reqs(&self, now: Instant, ttl: Duration) -> Vec<ReqId> {
        self.pins
            .iter()
            .take_while(|(at, _)| now.saturating_duration_since(*at) >= ttl)
            .map(|&(_, id)| id)
            .collect()
    }

    pub(crate) fn pop_expired_pin(&mut self, now: Instant, ttl: Duration) -> Option<PinId> {
        let &(at, id) = self.pins.first()?;
        if now.saturating_duration_since(at) < ttl {
            return None;
        }
        self.clear_pin(id)
    }

    pub(crate) fn next_pin_expiry(&self, ttl: Duration) -> Option<Instant> {
        self.pins.first()?.0.checked_add(ttl)
    }

    pub fn pinned_pages(&self) -> u64 {
        self.pinned_pages
    }

    pub fn get(&self, req_id: ReqId) -> Option<&PrefillQueueEntry> {
        self.entries.get(&req_id).map(|(_, entry)| entry)
    }

    pub fn cached_prefix(&self, req_id: ReqId, epoch: (u64, u64)) -> Option<&CachedPrefillPrefix> {
        self.prefix_cache
            .get(&req_id)
            .filter(|cached| cached.epoch == epoch)
    }

    pub(crate) fn set_cached_prefix(&mut self, req_id: ReqId, cached: CachedPrefillPrefix) {
        if self.entries.contains_key(&req_id) {
            self.prefix_cache.insert(req_id, cached);
        }
    }

    pub fn update_prefix_hit(&mut self, req_id: ReqId, hit: PrefixQueryResult) {
        if let Some((_, e)) = self.entries.get_mut(&req_id) {
            e.prefix_hit = hit;
        }
    }

    /// Tiers with at least one queued request.
    pub fn tiers(&self) -> impl Iterator<Item = &TierId> {
        self.groups.keys()
    }

    pub fn iter_tier(&self, tier: &TierId) -> impl Iterator<Item = &PrefillQueueEntry> {
        self.groups
            .get(tier)
            .into_iter()
            .flat_map(|g| &g.order)
            .filter_map(|(_, id)| self.get(*id))
    }

    /// Iterates live entries in FIFO enqueue order (skipping tombstoned IDs).
    pub fn iter_fifo(&self) -> impl Iterator<Item = &PrefillQueueEntry> {
        self.iter_through(self.epoch)
    }

    pub(crate) fn epoch(&self) -> u64 {
        self.epoch
    }

    pub(crate) fn iter_through(&self, end: u64) -> impl Iterator<Item = &PrefillQueueEntry> {
        self.order
            .iter()
            .take_while(move |(_, n)| end.wrapping_sub(*n) < 1 << 63)
            .filter_map(|(id, epoch)| {
                let (current, entry) = self.entries.get(id)?;
                (epoch == current).then_some(entry)
            })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    fn compact_head(&mut self) {
        let live = |(id, epoch): &Stamp| {
            self.entries
                .get(id)
                .is_some_and(|(current, _)| current == epoch)
        };
        while let Some(front) = self.order.front() {
            if live(front) {
                break;
            }
            self.order.pop_front();
        }
        if self.order.len() > self.entries.len().saturating_mul(2) + 64 {
            self.order.retain(live);
        }
    }
}

/// Where a waiting Decode handoff's unsealed KV currently resides.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum HandoffLocation {
    /// Still pinned on the Prefill GPU workspace (`p_lease` live).
    OnPrefillGpu,
    /// Offload D2H transfer to `HostHandoffStaging` is currently in flight.
    Offloading,
    /// Offloaded to `HostHandoffStaging`; Prefill GPU lease has been released.
    OffloadedToHost,
}

/// Request that has finished Prefill and is waiting for a Decode replica in its `TierId`.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct DecodeQueueEntry {
    pub job: PreprocessedJob,
    pub handoff: HandoffDesc,
    pub location: HandoffLocation,
    pub offload_ticket: Option<keel_engine_protocol::TransferId>,
    pub staging_grant: Option<StagingGrant>,
    pub pin: Option<PinId>,
    #[serde(with = "crate::router::migrate_work::clock")]
    pub enqueued_at: Instant,
}

/// Per-`TierId` queue of Prefill-completed requests waiting for Decode admission.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct DecodeQueue {
    pub(crate) waits: WaitIndex,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    entries: HashMap<ReqId, (u64, DecodeQueueEntry)>,
    #[serde(skip)]
    prefix_cache: HashMap<ReqId, CachedWorkspacePrefixes>,
    tiers: BTreeMap<TierId, DecodeTier>,
    epoch: u64,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct DecodeTier {
    order: VecDeque<Stamp>,
    #[serde(skip)]
    live: usize,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct DecodeLane {
    tier: TierId,
    next: usize,
    after: u64,
    through: u64,
}

impl DecodeQueue {
    pub fn prior_wait(&self, id: ReqId) -> Duration {
        self.waits.prior(id)
    }

    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, entry: DecodeQueueEntry) {
        let req_id = entry.job.req_id;
        let tier = entry.job.tier.clone();
        self.epoch = self.epoch.wrapping_add(1);
        if let Some((_, old)) = self.entries.insert(req_id, (self.epoch, entry)) {
            self.unlink(&old.job.tier);
        }
        self.prefix_cache.remove(&req_id);
        let lane = self.tiers.entry(tier).or_default();
        lane.order.push_back((req_id, self.epoch));
        lane.live += 1;
    }

    fn unlink(&mut self, tier: &TierId) {
        if let Some(lane) = self.tiers.get_mut(tier) {
            lane.live -= 1;
            if lane.live == 0 {
                self.tiers.remove(tier);
                return;
            }
            let live = |(id, epoch): &Stamp| {
                self.entries
                    .get(id)
                    .is_some_and(|(current, _)| current == epoch)
            };
            while lane.order.front().is_some_and(|s| !live(s)) {
                lane.order.pop_front();
            }
            if lane.order.len() > lane.live.saturating_mul(2) + 64 {
                lane.order.retain(live);
            }
        }
    }

    pub fn remove(&mut self, req_id: ReqId) -> Option<DecodeQueueEntry> {
        let (_, entry) = self.entries.remove(&req_id)?;
        self.prefix_cache.remove(&req_id);
        self.waits.remove(req_id);
        self.unlink(&entry.job.tier);
        Some(entry)
    }

    pub(crate) fn cached_prefix(
        &self,
        req_id: ReqId,
        epoch: (u64, u64),
        sealed: usize,
        replicas: &[&crate::ReplicaState],
    ) -> Option<&[(crate::ReplicaId, u32)]> {
        self.prefix_cache
            .get(&req_id)
            .filter(|c| {
                c.epoch == epoch
                    && c.sealed == sealed
                    && c.pools
                        .iter()
                        .copied()
                        .eq(replicas.iter().map(|r| (r.id, r.workspace_pool)))
            })
            .map(|c| c.local_hits.as_slice())
    }

    pub(crate) fn set_cached_prefix(&mut self, req_id: ReqId, cached: CachedWorkspacePrefixes) {
        if self.entries.contains_key(&req_id) {
            self.prefix_cache.insert(req_id, cached);
        }
    }

    pub(crate) fn tier_len(&self, tier: &TierId) -> usize {
        self.tiers.get(tier).map_or(0, |lane| lane.live)
    }

    pub(crate) fn start_sweep(&self, lanes: &mut VecDeque<DecodeLane>) {
        lanes.clear();
        lanes.extend(self.tiers.keys().map(|tier| DecodeLane {
            tier: tier.clone(),
            next: 0,
            after: 0,
            through: self.epoch,
        }));
    }

    /// Charge cancelled positions to the poll budget. In steady state the
    /// cursor advances by index. After a front removal or compaction, find
    /// the successor by enqueue stamp without replaying the visited prefix.
    pub(crate) fn next_in_sweep(
        &self,
        lanes: &mut VecDeque<DecodeLane>,
    ) -> Option<&DecodeQueueEntry> {
        let lane = lanes.front_mut()?;
        let Some(order) = self.tiers.get(&lane.tier).map(|tier| &tier.order) else {
            lanes.pop_front();
            return None;
        };
        if lane.next != 0 && order.get(lane.next - 1).is_none_or(|s| s.1 != lane.after) {
            lane.next = if order.front().is_some_and(|s| s.1 > lane.after) {
                0
            } else {
                order.partition_point(|s| s.1 <= lane.after)
            };
        }
        let Some(&(id, stamp)) = order.get(lane.next).filter(|s| s.1 <= lane.through) else {
            lanes.pop_front();
            return None;
        };
        lane.next += 1;
        if order.get(lane.next).is_some_and(|s| s.1 <= lane.through) {
            lane.after = stamp;
            if lanes.len() > 1 {
                lanes.rotate_left(1);
            }
        } else {
            lanes.pop_front();
        }
        let (current, entry) = self.entries.get(&id)?;
        (*current == stamp).then_some(entry)
    }

    pub fn get(&self, req_id: ReqId) -> Option<&DecodeQueueEntry> {
        self.entries.get(&req_id).map(|(_, entry)| entry)
    }

    pub fn get_mut(&mut self, req_id: ReqId) -> Option<&mut DecodeQueueEntry> {
        self.prefix_cache.remove(&req_id);
        self.entries.get_mut(&req_id).map(|(_, entry)| entry)
    }

    pub fn tiers(&self) -> impl Iterator<Item = &TierId> {
        self.tiers.keys()
    }

    pub fn iter_tier<'a>(
        &'a self,
        tier: &TierId,
    ) -> impl Iterator<Item = &'a DecodeQueueEntry> + 'a {
        self.tiers
            .get(tier)
            .into_iter()
            .flat_map(|q| q.order.iter())
            .filter_map(|(id, epoch)| {
                let (current, entry) = self.entries.get(id)?;
                (epoch == current).then_some(entry)
            })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

impl WaitIndex {
    fn rebuild(&mut self) -> Result<(), String> {
        for (&id, stamp) in &self.stamps {
            if stamp.last_block.load(Relaxed) > QueueBlock::PageHold as u8 {
                return Err("unknown queue blocker".into());
            }
            if let Some(deadline) = stamp.deadline {
                self.deadlines.insert((deadline, id));
            }
        }
        Ok(())
    }
}

impl PrefillQueue {
    pub(crate) fn rebuild(&mut self) -> Result<(), String> {
        self.waits.rebuild()?;
        let mut live = BTreeSet::new();
        for &(id, epoch) in &self.order {
            // Old attempts may remain in the FIFO as tombstones.
            if self.entries.get(&id).is_some_and(|e| e.0 == epoch) && !live.insert(id) {
                return Err("repeated prefill FIFO stamp".into());
            }
        }
        if live.len() != self.entries.len() || self.views.keys().any(|id| !live.contains(id)) {
            return Err("missing prefill FIFO entry".into());
        }
        for (&id, (epoch, entry)) in &self.entries {
            if entry.job.req_id != id
                || !self.waits.contains(id)
                || entry.pin.is_some() != entry.pinned_at.is_some()
                || (entry.pin.is_none() && entry.pinned_pages != 0)
                || entry.vision != crate::vision::VisionDemand::new(id, &entry.job.media_spans)
                || active_namespace_bytes(&entry.job)
                    .saturating_add(self.views.get(&id).map_or(0, PrefixViews::bytes))
                    > entry.approx_bytes
            {
                return Err("invalid prefill queue ownership".into());
            }
            if let Some(at) = entry.pinned_at {
                self.pins.insert((at, id));
            }
            let group = self.groups.entry(entry.job.tier.clone()).or_default();
            group.order.insert((*epoch, id));
            let pinned = u64::from(entry.pinned_pages);
            self.pinned_pages = self
                .pinned_pages
                .checked_add(pinned)
                .ok_or("prefill pin overflow")?;
            self.total_bytes = self
                .total_bytes
                .checked_add(entry.approx_bytes)
                .ok_or("prefill budget overflow")?;
            // The auxiliary usage-key cache accounts actual vector capacity on this host.
            self.usage_bytes += entry.job.usage_keys.capacity() * size_of::<PageKey>();
            group.pins += pinned;
            group.bytes += entry.approx_bytes;
        }
        Ok(())
    }
}

impl DecodeQueue {
    pub(crate) fn rebuild(&mut self, next_ticket: u64) -> Result<(), String> {
        self.waits.rebuild()?;
        let mut live = BTreeSet::new();
        for (tier, lane) in &mut self.tiers {
            for &(id, epoch) in &lane.order {
                let Some((current, entry)) = self.entries.get(&id) else {
                    continue;
                };
                if *current != epoch {
                    continue;
                }
                if !live.insert(id)
                    || entry.job.req_id != id
                    || entry.handoff.req_id != id
                    || entry.job.tier != *tier
                    || !self.waits.contains(id)
                    || (entry.location == HandoffLocation::Offloading)
                        != entry.offload_ticket.is_some()
                    || (entry.location != HandoffLocation::OnPrefillGpu)
                        != entry.staging_grant.is_some()
                    || entry
                        .offload_ticket
                        .is_some_and(|t| t.0 == 0 || t.0 >= next_ticket)
                {
                    return Err("invalid decode queue ownership".into());
                }
                lane.live += 1;
            }
            if lane.live == 0 {
                return Err("empty decode tier".into());
            }
        }
        if live.len() != self.entries.len() {
            return Err("missing decode FIFO entry".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod wait_tests {
    use super::*;

    #[test]
    fn ready_order_survives_bypass_and_preserves_wait_budget() {
        let mut queue = Continuations::default();
        let now = Instant::now();
        let tier = TierId::new("a");
        let make = |id, end, start| ResumeRef {
            unbounded: false,
            req: ReqId(id),
            owner_epoch: 2,
            move_id: id,
            arrival: now + Duration::from_millis(start),
            deadline: now + Duration::from_secs(end),
        };
        let head = make(7, 1, 1);
        let fits = make(8, 1, 1);
        for item in [make(1, 2, 0), make(2, 1, 2), fits, head] {
            queue.push(false, tier.clone(), item);
        }
        queue.push(true, tier.clone(), make(3, 1, 0));
        let ids = |q: &Continuations| q.candidates(false).map(|w| w.id().0).collect::<Vec<_>>();
        assert_eq!(ids(&queue), [7, 8, 2, 1]);
        queue.waits.enter(
            head.req,
            now,
            Duration::from_secs(2),
            Some(Duration::from_secs(3)),
        );
        queue.remove(false, &tier, fits);
        assert_eq!(ids(&queue), [7, 2, 1]);
        assert_eq!(queue.waits.deadline(head.req), Some(head.deadline));
        assert!(queue.waits.overdue(head.req, head.deadline));
        queue.waits.leave(head.req);
        assert_eq!(queue.waits.next(), None);
    }

    #[test]
    fn producer_pressure_tracks_the_current_queue_blocker() {
        let mut queue = PrefillQueue::new(8, 4096);
        let id = ReqId(9);
        queue.waits.enter(id, Instant::now(), Duration::ZERO, None);
        for reason in [QueueBlock::Quota, QueueBlock::Handoff, QueueBlock::Prefix] {
            queue.observe_block(id, reason);
            assert!(!queue.may_wait_for_prefill(id));
            queue.observe_block(id, QueueBlock::Capacity);
            assert!(queue.may_wait_for_prefill(id));
        }
    }

    #[test]
    fn blocker_suppression_follows_a_single_queue_visit() {
        let id = ReqId(9);
        let now = Instant::now();
        let mut waits = WaitIndex::default();
        waits.enter(id, now, Duration::ZERO, None);
        let stamp = &waits.stamps[&id];
        assert!(stamp.transition(QueueBlock::Quota));
        assert!(!stamp.transition(QueueBlock::Quota));
        assert!(stamp.transition(QueueBlock::Workspace));
        assert!(!stamp.transition(QueueBlock::Workspace));
        waits.enter(id, now, Duration::from_secs(1), None);
        assert!(waits.stamps[&id].transition(QueueBlock::Workspace));
    }

    #[test]
    fn retries_keep_queue_cost_and_cancellation_disarms_the_correct_timeout() {
        let at = Instant::now();
        let mut index = WaitIndex::default();
        let limit = Some(Duration::from_secs(25));
        index.enter(ReqId(1), at, Duration::ZERO, limit);
        index.enter(
            ReqId(2),
            at + Duration::from_secs(1),
            Duration::from_secs(20),
            limit,
        );
        assert_eq!(index.next(), Some(at + Duration::from_secs(6)));
        assert_eq!(
            index.expired_limited(at + Duration::from_secs(6), 1),
            vec![ReqId(2)]
        );
        index.remove(ReqId(2));
        assert_eq!(index.next(), Some(at + Duration::from_secs(25)));
        index.enter(ReqId(1), at, Duration::ZERO, None);
        assert_eq!(index.next(), None);
        // Explicit cancellation must also recognize undelivered work
        // when both the stage and group timeouts are disabled.
        assert!(index.contains(ReqId(1)));
        assert!(index.leave(ReqId(1)).is_some());
        assert!(index.stamps.is_empty());
    }
}
