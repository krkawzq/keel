//! Fixed-row embedding admission. Idle rows are evictable, so only live references count.
use crate::{MediaSpanInput, ReplicaId, ReplicaState, ReqId};
use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Arc, OnceLock};

type Digest = [u8; 16];

#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VisionDemand {
    req: ReqId,
    rows: u64,
    items: Box<[(Digest, u32)]>,
}

impl VisionDemand {
    pub(crate) fn new(req: ReqId, spans: &[MediaSpanInput]) -> Option<Arc<Self>> {
        if spans.is_empty() {
            return None;
        }
        let mut items: Vec<_> = spans
            .iter()
            .map(|s| (s.media_id, s.end_token.saturating_sub(s.start_token)))
            .collect();
        // A repeated image has one embedding even when the prompt uses it several times.
        items.sort_unstable_by_key(|&(id, rows)| (id, std::cmp::Reverse(rows)));
        items.dedup_by_key(|item| item.0);
        Some(Arc::new(Self {
            req,
            rows: items.iter().map(|&(_, rows)| u64::from(rows)).sum(),
            items: items.into_boxed_slice(),
        }))
    }

    pub fn exceeds(&self, replica: &ReplicaState) -> bool {
        capacity(replica).is_some_and(|limit| self.rows > limit)
    }
}

fn capacity(replica: &ReplicaState) -> Option<u64> {
    replica
        .capabilities
        .extensions
        .get("vision_cache_tokens")?
        .as_u64()
}

#[derive(Default)]
struct Digests {
    rows: u64,
    refs: HashMap<Digest, (u32, u32)>,
}

impl Digests {
    fn add(&mut self, demand: &VisionDemand, already_live: Option<&Digests>) {
        for &(id, rows) in &demand.items {
            if already_live.is_some_and(|u| u.refs.contains_key(&id)) {
                continue;
            }
            let (count, _) = self.refs.entry(id).or_insert_with(|| {
                self.rows += u64::from(rows);
                (0, rows)
            });
            *count += 1;
        }
    }

    fn remove(&mut self, demand: &VisionDemand) {
        for &(id, _) in &demand.items {
            if let Entry::Occupied(mut entry) = self.refs.entry(id) {
                let (count, rows) = entry.get_mut();
                *count -= 1;
                if *count == 0 {
                    self.rows -= u64::from(*rows);
                    entry.remove();
                }
            }
        }
    }
}

// Keep the common path independent of image count. Only materialize the shared
// digest index when the sum of whole requests would exceed the replica budget.
// The projection borrows a stable live set for one pass and excludes its digests.
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Usage {
    pending: usize,
    pending_generation: Option<u64>,
    upper: u64,
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    requests: HashMap<ReqId, Arc<VisionDemand>>,
    #[serde(skip)]
    index: OnceLock<Digests>,
}

impl Usage {
    fn digests(&self) -> &Digests {
        self.index.get_or_init(|| {
            let mut index = Digests::default();
            for request in self.requests.values() {
                index.add(request, None);
            }
            index
        })
    }

    fn add(&mut self, demand: &Arc<VisionDemand>) {
        self.upper += demand.rows;
        if let Some(index) = self.index.get_mut() {
            index.add(demand, None);
        }
        self.requests.insert(demand.req, Arc::clone(demand));
    }

    fn remove(&mut self, id: ReqId) {
        if let Some(demand) = self.requests.remove(&id) {
            self.upper -= demand.rows;
            if let Some(index) = self.index.get_mut() {
                index.remove(&demand);
            }
        }
    }
}

/// Maintained by the router from PrepareVision through the end of Prefill.
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct VisionLedger {
    #[serde(serialize_with = "crate::router::migrate_work::sorted_map")]
    live: HashMap<ReplicaId, Usage>,
}

/// Per-replica additions in one policy pass. A projection borrows the current
/// live set, so proposals do not need to copy it or acquire shared ownership.
pub struct VisionProjection<'a> {
    live: Option<&'a Usage>,
    limit: u64,
    upper: u64,
    added: Vec<&'a VisionDemand>,
    index: std::cell::OnceCell<Digests>,
}

impl<'a> VisionProjection<'a> {
    fn new(live: Option<&'a Usage>, limit: u64) -> Self {
        Self {
            live,
            limit,
            upper: live.map_or(0, |u| u.upper),
            added: Vec::new(),
            index: Default::default(),
        }
    }

    pub fn fits(&self, demand: &VisionDemand) -> bool {
        if self.upper.saturating_add(demand.rows) <= self.limit {
            return true;
        }
        if demand.rows > self.limit {
            return false;
        }
        let live = self.live.map(Usage::digests);
        let added = self.index.get_or_init(|| {
            let mut index = Digests::default();
            for request in &self.added {
                index.add(request, live);
            }
            index
        });
        let mut left = self
            .limit
            .saturating_sub(live.map_or(0, |u| u.rows) + added.rows);
        if demand.rows <= left {
            return true;
        }
        for &(id, rows) in &demand.items {
            if !live.is_some_and(|u| u.refs.contains_key(&id)) && !added.refs.contains_key(&id) {
                let Some(rest) = left.checked_sub(u64::from(rows)) else {
                    return false;
                };
                left = rest;
            }
        }
        true
    }

    pub fn charge(&mut self, demand: &'a VisionDemand) {
        if self.limit == u64::MAX {
            return;
        }
        self.upper += demand.rows;
        if let Some(index) = self.index.get_mut() {
            index.add(demand, self.live.map(Usage::digests));
        } else {
            self.added.push(demand);
        }
    }
}

impl VisionLedger {
    pub fn project(&self, replica: &ReplicaState) -> VisionProjection<'_> {
        VisionProjection::new(
            self.live.get(&replica.id),
            capacity(replica).unwrap_or(u64::MAX),
        )
    }

    pub(crate) fn pending(&self, id: ReplicaId) -> usize {
        self.live.get(&id).map_or(0, |u| u.pending)
    }

    /// A role change invalidates every pending placement for its old generation.
    /// Mixed generations require an individual check until the owner drains.
    pub(crate) fn pending_current(&self, mut current: impl FnMut(ReplicaId, u64) -> bool) -> bool {
        self.live.iter().all(|(&id, usage)| {
            usage.pending == 0
                || usage
                    .pending_generation
                    .is_some_and(|generation| current(id, generation))
        })
    }

    pub(crate) fn prepared(&mut self, id: ReplicaId) {
        if let Entry::Occupied(mut entry) = self.live.entry(id) {
            let usage = entry.get_mut();
            usage.pending -= 1;
            if usage.pending == 0 && usage.requests.is_empty() {
                entry.remove();
            }
        }
    }

    pub(crate) fn reserve(&mut self, replica: &ReplicaState, demand: &Arc<VisionDemand>) -> bool {
        let limit = capacity(replica);
        if limit.is_some_and(|max| demand.rows > max) {
            return false;
        }
        let usage = self.live.entry(replica.id).or_default();
        if usage.pending >= replica.capabilities.max_seqs as usize {
            return false;
        }
        if let Some(max) = limit {
            if usage.upper.saturating_add(demand.rows) > max
                && !VisionProjection::new(Some(usage), max).fits(demand)
            {
                return false;
            }
            usage.add(demand);
        }
        if usage.pending == 0 {
            usage.pending_generation = Some(replica.role_generation);
        } else if usage.pending_generation != Some(replica.role_generation) {
            usage.pending_generation = None;
        }
        usage.pending += 1;
        true
    }

    pub(crate) fn release(&mut self, replica: ReplicaId, req: ReqId) {
        if let Entry::Occupied(mut entry) = self.live.entry(replica) {
            entry.get_mut().remove(req);
            if entry.get().requests.is_empty() && entry.get().pending == 0 {
                entry.remove();
            }
        }
    }
}

impl VisionLedger {
    pub(crate) fn validate_placements(
        &self,
        mut pending: HashMap<ReplicaId, usize>,
    ) -> Result<(), String> {
        for (&replica, usage) in &self.live {
            let mut rows = 0u64;
            for (&req, demand) in &usage.requests {
                if req != demand.req
                    || demand.items.windows(2).any(|p| p[0].0 >= p[1].0)
                    || demand
                        .items
                        .iter()
                        .map(|item| u64::from(item.1))
                        .sum::<u64>()
                        != demand.rows
                {
                    return Err("invalid vision demand".into());
                }
                rows = rows.checked_add(demand.rows).ok_or("vision row overflow")?;
            }
            if rows != usage.upper || pending.remove(&replica).unwrap_or_default() != usage.pending
            {
                return Err("inconsistent vision reservations".into());
            }
        }
        if !pending.is_empty() {
            return Err("unreserved vision placement".into());
        }
        Ok(())
    }
}
