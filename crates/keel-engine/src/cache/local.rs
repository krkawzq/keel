use std::collections::{HashMap, HashSet};

use keel_engine_protocol::Coverage;
use keel_pages as pages;
use parking_lot::Mutex;

use super::*;
use keel_scheduling::kv::{ArenaConfig, restore};
use pages::catalog::{CheckpointRead, ReqNodeId};

type SourceSelector = dyn Fn(&[SlotRef]) -> Option<SlotRef> + Send + Sync;

/// A registered logical page and its physical copies.
pub type PageRecord = (Key, Option<Key>, u32, Vec<SlotRef>);

/// Slot occupancy and eviction state of a local pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PoolStats {
    /// Sum of live region quotas.
    pub quota: u32,
    /// Slots allocated to the pool.
    pub used: u32,
    /// Slots being copied out.
    pub evacuating: u32,
    /// Unpinned nodes across the pool's eviction and parked lists.
    pub nodes: u32,
    /// Nodes on the parked eviction list.
    pub parked: u32,
}

/// An in-process cache control implementation with one serialized directory.
pub struct LocalCache {
    workspace_owner: std::sync::Arc<()>,
    domain: Domain,
    state: Mutex<State>,
    select: Option<Box<SourceSelector>>,
    wakers: Mutex<Vec<std::sync::Weak<keel_engine_protocol::Notifier>>>,
}

type FrontierSlots = Vec<(KindId, SlotRef)>;

struct LocalFrontierPool {
    capacity_groups: u32,
    snapshot_regions: Vec<(KindId, RegionId)>,
    tail_regions: Vec<(KindId, RegionId)>,
}

struct State {
    checkpoint_grants: u64,
    arenas: Vec<Option<ArenaConfig>>,
    contracts: Vec<Capabilities>,
    dir: pages::Directory,
    next_id: u64,
    leases: HashMap<LeaseId, Lease>,
    loads: HashMap<TicketId, LoadTicket>,
    pending_loads: HashMap<pages::Ticket, TicketId>,
    moves: HashMap<TicketId, pages::Ticket>,
    pools: Vec<PoolClass>,
    failed: HashSet<RegionId>,
    frontier_pools: HashMap<pages::FrontierPoolId, LocalFrontierPool>,
    frontier_admissions_enabled: bool,
    min_frontier_branch_tokens: u32,
    frontier_obs: keel_scheduling::metrics::FrontierObservabilityMetrics,
}

struct Lease {
    restoring: Option<(CheckpointRead, ReqNodeId)>,
    frontier_read: Option<pages::FrontierReadPin>,
    fork_page_pin: Option<pages::PinId>,
    native: pages::LeaseId,
    tickets: HashSet<TicketId>,
    prompt_full_pages: u32,
}

struct LoadTicket {
    state: LoadState,
    users: usize,
}

enum LoadState {
    Pending {
        native: pages::Ticket,
        sources: HashSet<RegionId>,
    },
    Finished {
        ok: bool,
    },
}

impl From<pages::ConfigError> for CacheError {
    fn from(error: pages::ConfigError) -> Self {
        match error {
            pages::ConfigError::TooManySlots => Self::TooManySlots,
            pages::ConfigError::TooManyPools => Self::TooManyPools,
            error => Self::Config(error.to_string()),
        }
    }
}

impl From<pages::Error> for CacheError {
    fn from(error: pages::Error) -> Self {
        match error {
            pages::Error::NotCached => Self::NotCached,
            pages::Error::Broken => Self::Broken,
            pages::Error::UnknownLease => Self::UnknownLease,
            pages::Error::UnknownTicket => Self::UnknownTicket,
            pages::Error::Exhausted {
                pool,
                kind,
                requested,
                available,
            } => Self::Exhausted {
                pool: PoolId(pool.0),
                kind: KindId(kind.0),
                requested,
                available,
            },
            error => Self::Operation(error.to_string()),
        }
    }
}

fn slot(dir: &pages::Directory, id: pages::SlotId) -> SlotRef {
    SlotRef {
        span: dir.span(id),
        region: RegionId(id.region().0),
        index: id.index(),
    }
}

fn pages_slot(slot: SlotRef) -> pages::SlotId {
    pages::SlotId::new(pages::RegionId(slot.region.0), slot.index)
}

fn pages_kind(kind: KindId) -> pages::KindId {
    pages::KindId(kind.0)
}

impl LocalCache {
    /// Creates a cache with default placement and source selection.
    ///
    /// The domain must have at most 64 kinds.
    pub fn new(domain: Domain) -> Self {
        Self::with_placement(domain, Box::new(pages::DefaultPlacement))
    }

    /// Creates a cache with caller-defined placement under the directory lock.
    ///
    /// The domain must have at most 64 kinds.
    pub fn with_placement(domain: Domain, placement: Box<dyn pages::Placement>) -> Self {
        let kinds: Vec<_> = domain
            .kinds
            .iter()
            .map(|(_, c)| match c {
                Coverage::EveryPage => pages::Coverage::EveryPage,
                Coverage::Boundary => pages::Coverage::Boundary,
                Coverage::Handoff => pages::Coverage::Request,
            })
            .collect();
        Self {
            workspace_owner: std::sync::Arc::new(()),
            domain,
            state: Mutex::new(State {
                checkpoint_grants: 0,
                arenas: Vec::new(),
                contracts: Vec::new(),
                dir: pages::Directory::with_placement(&kinds, placement),
                next_id: 0,
                leases: HashMap::new(),
                loads: HashMap::new(),
                pending_loads: HashMap::new(),
                moves: HashMap::new(),
                pools: Vec::new(),
                failed: HashSet::new(),
                frontier_pools: HashMap::new(),
                frontier_admissions_enabled: true,
                min_frontier_branch_tokens: 0,
                frontier_obs: Default::default(),
            }),
            select: None,
            wakers: Mutex::default(),
        }
    }

    /// Apply a retention rule to chained prefix reclaim under the directory lock.
    pub fn with_eviction_policy(mut self, policy: Box<dyn pages::EvictionPolicy>) -> Self {
        self.state.get_mut().dir.set_eviction_policy(Some(policy));
        self
    }

    /// Installs a source selector called under the directory lock.
    /// Returning no candidate, or an address outside the candidates, fails admission.
    pub fn with_source(mut self, select: Box<SourceSelector>) -> Self {
        self.select = Some(select);
        self
    }

    /// Number of admission grants that included a checkpoint restoration.
    pub fn checkpoint_grants(&self) -> u64 {
        self.state.lock().checkpoint_grants
    }

    /// Checks directory structure, slot ownership and load ticket references.
    pub fn check_invariants(&self) -> Result<(), String> {
        let state = self.state.lock();
        state.dir.check_invariants()?;
        let mut users = HashMap::<TicketId, usize>::new();
        for lease in state.leases.values() {
            if state.dir.lease(lease.native).is_none() {
                return Err("missing native lease".into());
            }
            for &id in &lease.tickets {
                *users.entry(id).or_default() += 1;
            }
        }
        let mut pending = 0;
        for (&id, load) in &state.loads {
            let users = users.remove(&id).unwrap_or(0);
            if users != load.users {
                return Err(format!("wrong reference count for {id:?}"));
            }
            match load.state {
                LoadState::Pending { native, .. } => {
                    if state.pending_loads.get(&native) != Some(&id) {
                        return Err(format!("missing pending mapping for {id:?}"));
                    }
                    pending += 1;
                }
                LoadState::Finished { .. } if users == 0 => {
                    return Err(format!("unused completion for {id:?}"));
                }
                LoadState::Finished { .. } => {}
            }
        }
        if !users.is_empty() || pending != state.pending_loads.len() {
            return Err("unmapped load ticket".into());
        }
        Ok(())
    }

    /// Number of live leases.
    pub fn live_leases(&self) -> usize {
        self.state.lock().leases.len()
    }

    /// Number of unacknowledged loads and moves, excluding retained completions.
    pub fn live_tickets(&self) -> usize {
        let state = self.state.lock();
        state.pending_loads.len() + state.moves.len()
    }

    /// Lists registered pages as (key, previous key, depth, copies).
    pub fn pages(&self) -> Vec<PageRecord> {
        let state = self.state.lock();
        state
            .dir
            .pages()
            .map(|page| {
                (
                    Key(page.key.0),
                    page.prev.map(|key| Key(key.0)),
                    page.depth,
                    page.slots.map(|id| slot(&state.dir, id)).collect(),
                )
            })
            .collect()
    }

    /// Returns occupancy statistics for a pool.
    pub fn pool_stats(&self, pool: PoolId) -> PoolStats {
        let stats = self.state.lock().dir.pool_stats(pages::PoolId(pool.0));
        PoolStats {
            quota: stats.quota,
            used: stats.used,
            evacuating: stats.evacuating,
            nodes: stats.nodes,
            parked: stats.parked,
        }
    }

    /// Retention decisions made in this pool, including synchronous allocation.
    pub fn eviction_stats(&self, pool: PoolId) -> pages::EvictionStats {
        self.state.lock().dir.eviction_stats(pages::PoolId(pool.0))
    }

    /// Returns slots currently available in a pool for a kind.
    pub fn available(&self, pool: PoolId, kind: KindId) -> u32 {
        self.state
            .lock()
            .dir
            .available(pages::PoolId(pool.0), pages_kind(kind))
    }

    /// Canonical incarnation of a registered page, or `None` if not cached.
    pub fn page_incarnation(&self, key: Key) -> Option<u64> {
        self.state.lock().dir.page_incarnation(key)
    }

    /// Whether a page with `key` is currently registered in the local directory.
    pub fn has_page(&self, key: Key) -> bool {
        self.page_incarnation(key).is_some()
    }

    // ---- Host Frontier Group Directory API (in-process parity with ClusterCache) ----

    /// Registers a dedicated `HostLocal` or `HostPool` frontier arena in the
    /// local directory. Rejects `GpuWorkspace` and `Storage` tiers, and works
    /// even when regular host page slots are zero.
    pub fn register_frontier_pool(
        &self,
        arena: &crate::HostFrontierArena,
        tier: pages::FrontierRouteTier,
        node: pages::FrontierNodeId,
    ) -> Result<pages::FrontierPoolId, CacheError> {
        let mut state = self.state.lock();
        let region_ids = arena
            .regions()
            .iter()
            .map(|&(_, r)| pages::RegionId(r.0))
            .collect();
        let spec = pages::FrontierPoolSpec {
            node,
            tier,
            capacity_groups: arena.groups(),
            group_bytes: arena.capacity().group_bytes,
            region_ids,
        };
        let resolved_tier = tier
            .try_into_frontier_tier()
            .map_err(|e| CacheError::Operation(e.to_string()))?;
        let pool_id = state
            .dir
            .register_frontier_pool(spec)
            .map_err(|e| CacheError::Operation(e.to_string()))?;
        match resolved_tier {
            pages::FrontierTier::HostLocal => {
                state.frontier_obs.allocated_frontier_bytes_host_local = state
                    .frontier_obs
                    .allocated_frontier_bytes_host_local
                    .saturating_add(arena.actual_bytes());
                state.frontier_obs.allocated_frontier_groups_host_local = state
                    .frontier_obs
                    .allocated_frontier_groups_host_local
                    .saturating_add(arena.groups());
            }
            pages::FrontierTier::HostPool => {
                state.frontier_obs.allocated_frontier_bytes_host_pool = state
                    .frontier_obs
                    .allocated_frontier_bytes_host_pool
                    .saturating_add(arena.actual_bytes());
                state.frontier_obs.allocated_frontier_groups_host_pool = state
                    .frontier_obs
                    .allocated_frontier_groups_host_pool
                    .saturating_add(arena.groups());
            }
        }
        state.frontier_pools.insert(
            pool_id,
            LocalFrontierPool {
                capacity_groups: arena.groups(),
                snapshot_regions: arena.snapshot_regions().to_vec(),
                tail_regions: arena.tail_regions().to_vec(),
            },
        );
        Ok(pool_id)
    }

    /// Enables or disables new host frontier admissions/reservations (rollback control).
    /// Existing active transfer readers and in-flight handoffs drain cleanly.
    pub fn set_frontier_admissions_enabled(&self, enabled: bool) {
        self.state.lock().frontier_admissions_enabled = enabled;
    }

    /// Returns whether host frontier pools are registered and accepting new saves/reads.
    pub fn has_frontier_pools(&self) -> bool {
        let state = self.state.lock();
        state.frontier_admissions_enabled && !state.frontier_pools.is_empty()
    }

    /// Resolves physical lockstep `(snapshot_slots, tail_slots)` for a reserved or
    /// pinned host frontier slot index.
    pub fn frontier_slot_locations(
        &self,
        pool: pages::FrontierPoolId,
        slot_index: u32,
        tail_present: bool,
    ) -> Option<(FrontierSlots, FrontierSlots)> {
        let state = self.state.lock();
        let meta = state.frontier_pools.get(&pool)?;
        if slot_index >= meta.capacity_groups {
            return None;
        }
        let snapshots = meta
            .snapshot_regions
            .iter()
            .map(|&(k, r)| {
                (
                    k,
                    SlotRef {
                        region: r,
                        index: slot_index,
                        span: None,
                    },
                )
            })
            .collect();
        let tails = if tail_present {
            meta.tail_regions
                .iter()
                .map(|&(k, r)| {
                    (
                        k,
                        SlotRef {
                            region: r,
                            index: slot_index,
                            span: None,
                        },
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Some((snapshots, tails))
    }

    /// Reserves a generation-tagged host Frontier Group slot (`ReserveFrontier`).
    pub fn reserve_frontier(
        &self,
        req: pages::ReserveFrontierReq,
    ) -> Result<pages::ReserveFrontierOutcome, CacheError> {
        let mut state = self.state.lock();
        if !state.frontier_admissions_enabled {
            state
                .frontier_obs
                .record_skip(keel_scheduling::metrics::FrontierSaveSkipReason::Disabled);
            return Ok(pages::ReserveFrontierOutcome::Skipped(
                pages::SkipReason::NoPoolAvailable,
            ));
        }
        let outcome = state
            .dir
            .reserve_frontier(req)
            .map_err(|e| CacheError::Operation(e.to_string()))?;
        if let pages::ReserveFrontierOutcome::Skipped(reason) = outcome {
            match reason {
                pages::SkipReason::NoPoolAvailable => {
                    state
                        .frontier_obs
                        .record_skip(keel_scheduling::metrics::FrontierSaveSkipReason::Disabled);
                }
                pages::SkipReason::CapacityExhausted => {
                    state.frontier_obs.record_skip(
                        keel_scheduling::metrics::FrontierSaveSkipReason::CapacityExhausted,
                    );
                }
            }
        }
        Ok(outcome)
    }

    /// Marks a reserved host Frontier Group as actively `Writing`.
    pub fn mark_frontier_writing(
        &self,
        reservation: pages::FrontierReservation,
    ) -> Result<(), CacheError> {
        self.state
            .lock()
            .dir
            .mark_frontier_writing(reservation)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Publishes a completed host Frontier Group (`FrontierWritten`), joining
    /// with confirmed physical seal progress on `lease` (when supplied) before
    /// making the group searchable.
    pub fn commit_frontier(
        &self,
        lease: Option<LeaseId>,
        reservation: pages::FrontierReservation,
        commit: pages::FrontierCommit,
    ) -> Result<pages::CommitOutcome, CacheError> {
        let mut state = self.state.lock();
        if let Some(lease_id) = lease {
            let native = state.native_lease(lease_id)?;
            let depth = commit.position / u64::from(commit.page_tokens.max(1));
            if commit.page_tokens != self.domain.page_tokens
                || !state
                    .dir
                    .frontier_matches_lease(native, &commit, depth as u32)
            {
                let _ = state
                    .dir
                    .abort_frontier_write(reservation, commit.writer_fenced);
                state.frontier_obs.record_skip(
                    keel_scheduling::metrics::FrontierSaveSkipReason::CanonicalConflict,
                );
                return Err(CacheError::Operation(
                    "frontier commit precedes confirmed physical seal or lease is conflicted"
                        .into(),
                ));
            }
        }
        let payload = commit.payload_bytes;
        let outcome = state
            .dir
            .commit_frontier(reservation, commit)
            .map_err(|e| CacheError::Operation(e.to_string()))?;
        state.frontier_obs.transferred_payload_bytes = state
            .frontier_obs
            .transferred_payload_bytes
            .saturating_add(payload);
        Ok(outcome)
    }

    /// Aborts an in-flight frontier reservation or write.
    pub fn abort_frontier_write(
        &self,
        reservation: pages::FrontierReservation,
        writer_fenced: bool,
    ) -> Result<(), CacheError> {
        self.state
            .lock()
            .dir
            .abort_frontier_write(reservation, writer_fenced)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Completes the writer fence for an aborted or invalidated frontier write.
    pub fn finish_frontier_writer_fence(
        &self,
        reservation: pages::FrontierReservation,
    ) -> Result<(), CacheError> {
        self.state
            .lock()
            .dir
            .finish_frontier_writer_fence(reservation)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Pins a `Ready` or `Moving` frontier group for fork reads.
    pub fn pin_frontier_read(
        &self,
        group: pages::FrontierGroupId,
    ) -> Result<(pages::FrontierReadPin, pages::FrontierReadGrant), CacheError> {
        self.state
            .lock()
            .dir
            .pin_frontier_read(group)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Releases a frontier read pin after physical reads have fenced.
    pub fn unpin_frontier_read(&self, pin: pages::FrontierReadPin) -> Result<bool, CacheError> {
        self.state
            .lock()
            .dir
            .unpin_frontier_read(pin)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Starts an atomic `HostLocal <-> HostPool` frontier tier move.
    pub fn begin_frontier_move(
        &self,
        group: pages::FrontierGroupId,
        dst_tier: pages::FrontierRouteTier,
        preferred_dst_node: Option<pages::FrontierNodeId>,
    ) -> Result<pages::FrontierMoveGrant, CacheError> {
        self.state
            .lock()
            .dir
            .begin_frontier_move(group, dst_tier, preferred_dst_node)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Commits a frontier tier move atomically.
    pub fn commit_frontier_move(
        &self,
        move_id: pages::FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), CacheError> {
        self.state
            .lock()
            .dir
            .commit_frontier_move(move_id, src_read_fenced, dst_write_fenced)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Aborts a frontier tier move, keeping the healthy source generation reserved until fenced.
    pub fn abort_frontier_move(
        &self,
        move_id: pages::FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), CacheError> {
        self.state
            .lock()
            .dir
            .abort_frontier_move(move_id, src_read_fenced, dst_write_fenced)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Finishes delayed move fences for an already-aborted move.
    pub fn finish_frontier_move_fences(
        &self,
        move_id: pages::FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), CacheError> {
        self.state
            .lock()
            .dir
            .finish_frontier_move_fences(move_id, src_read_fenced, dst_write_fenced)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Invalidates all frontier groups anchored on `key`.
    pub fn invalidate_frontier_anchor(&self, key: Key) -> usize {
        self.state.lock().dir.invalidate_frontier_anchor(key)
    }

    /// Invalidates all frontier pools hosted on `node`.
    pub fn invalidate_frontier_node(
        &self,
        node: pages::FrontierNodeId,
        quarantine_until_fenced: bool,
    ) -> usize {
        self.state
            .lock()
            .dir
            .invalidate_frontier_node(node, quarantine_until_fenced)
    }

    /// Invalidates a single frontier group.
    pub fn invalidate_frontier_group(
        &self,
        group: pages::FrontierGroupId,
        quarantine_slot: bool,
    ) -> Result<(), CacheError> {
        self.state
            .lock()
            .dir
            .invalidate_frontier_group(group, quarantine_slot)
            .map_err(|e| CacheError::Operation(e.to_string()))
    }

    /// Searches retained host Frontier Groups for `lease`, selects the optimal
    /// [`keel_scheduling::kv::RestorePlan`] via the shared pure planner, pins
    /// the frontier group (and any older sealed page for `SealedPageClone`
    /// Sets the minimum restored cursor (in tokens) required for host frontier /
    /// partial-page branch reuse (`0` disables).
    pub fn set_min_frontier_branch_tokens(&self, tokens: u32) {
        self.state.lock().min_frontier_branch_tokens = tokens;
    }

    pub fn min_frontier_branch_tokens(&self) -> u32 {
        self.state.lock().min_frontier_branch_tokens
    }

    /// Evaluates host FrontierDirectory candidates, pins the winning frontier
    /// without inserting its key into the lease's page table), and returns the
    /// copy plan (`LogicalCopy`s) and tier.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_and_pin_frontier_restore(
        &self,
        lease: LeaseId,
        caps: &Capabilities,
        tenant: &[u8],
        tokens: &[u32],
        page_keys: &[Key],
        media: &[crate::MediaInput],
        matched: u32,
    ) -> Option<(
        keel_scheduling::kv::RestorePlan,
        Vec<crate::LogicalCopy>,
        pages::FrontierTier,
    )> {
        let mut state = self.state.lock();
        if !state.frontier_admissions_enabled || state.frontier_pools.is_empty() {
            return None;
        }
        // A second planning pass cannot retire a reader still owned by DMA.
        if state.leases.get(&lease)?.frontier_read.is_some() {
            return None;
        }
        let native = state.native_lease(lease).ok()?;
        let policy = keel_scheduling::kv::RestorePolicy::from_caps(caps);
        if !policy.can_reach_frontier(
            matched,
            tokens.len() as u64,
            state.min_frontier_branch_tokens,
        ) {
            return None;
        }
        let resume = keel_scheduling::kv::ResumeInput::new(caps, tenant, tokens, page_keys, media);
        let spans = resume.media_spans();
        let pt = policy.page_tokens.max(1);
        let protected_end = u64::from(matched) * pt;
        let min_frontier = u64::from(state.min_frontier_branch_tokens);

        let matches: Vec<_> = keel_scheduling::kv::evaluate_frontier_candidates(
            &state.dir,
            &policy,
            caps,
            resume.scope,
            resume.format,
            tokens,
            page_keys,
            media,
            matched,
            32,
            |tier, _node, _sealed| {
                Some(match tier {
                    pages::FrontierTier::HostLocal => 1,
                    pages::FrontierTier::HostPool => 2,
                })
            },
        )
        .into_iter()
        .filter(|m| min_frontier == 0 || m.candidate.common_prefix_end >= min_frontier)
        .collect();
        if matches.is_empty() {
            return None;
        }
        let (plan, selected) = keel_scheduling::kv::select_best_frontier_restore(
            &policy,
            tokens.len() as u64,
            protected_end,
            &spans,
            &matches,
        );
        let chosen = selected?;
        if min_frontier > 0 && plan.cursor < min_frontier {
            return None;
        }
        let (read_pin, grant) = state.dir.pin_frontier_read(chosen.group_id).ok()?;

        // Resolve copy sources & destinations against the admitted lease.
        let mut fork_pin: Option<pages::PinId> = None;
        let build_copies = (|| -> Option<Vec<crate::LogicalCopy>> {
            let pool_meta = state.frontier_pools.get(&grant.alloc.pool)?;
            let view = state.dir.lease(native)?;
            let mut copies = Vec::new();
            // 1. Snapshot copies (Handoff kinds)
            for &(kind, src_region) in &pool_meta.snapshot_regions {
                let dst_id = *view
                    .private()
                    .iter()
                    .find(|s| state.dir.region_kind(s.region()) == Some(pages_kind(kind)))?;
                copies.push(crate::LogicalCopy {
                    kind,
                    anchor: crate::LogicalAnchor::State {
                        position: grant.position,
                    },
                    src: SlotRef {
                        region: src_region,
                        index: grant.alloc.slot,
                        span: None,
                    },
                    dst: slot(&state.dir, dst_id),
                });
            }
            // 2. Partial-page tail copies (either FrontierPrivateTail or SealedPageClone)
            if let Some(tc) = plan.tail_copies.first() {
                match tc.source {
                    keel_scheduling::kv::TailCopySource::FrontierPrivateTail { .. } => {
                        for &(kind, src_region) in &pool_meta.tail_regions {
                            let table = view.table(pages_kind(kind))?;
                            let dst_id = *table.get(tc.page_index as usize)?;
                            copies.push(crate::LogicalCopy {
                                kind,
                                anchor: crate::LogicalAnchor::Tail {
                                    index: tc.page_index,
                                    valid_tokens: tc.valid_tokens,
                                },
                                src: SlotRef {
                                    region: src_region,
                                    index: grant.alloc.slot,
                                    span: None,
                                },
                                dst: slot(&state.dir, dst_id),
                            });
                        }
                    }
                    keel_scheduling::kv::TailCopySource::SealedPageClone {
                        source_page_key,
                        source_incarnation,
                    } => {
                        // Pin the older branch's sealed full page WITHOUT inserting its key
                        // into the new request's page table as a shared page.
                        let (pin, page_copies) = state
                            .dir
                            .pin_page_for_fork(source_page_key, source_incarnation)
                            .ok()?;
                        fork_pin = Some(pin);
                        let view = state.dir.lease(native)?;
                        for kind in self.domain.kinds_with(Coverage::EveryPage) {
                            let pk = pages_kind(kind);
                            let src_id = page_copies
                                .iter()
                                .find(|&&(k, _)| k == pk)
                                .map(|&(_, s)| s)?;
                            let table = view.table(pk)?;
                            let dst_id = *table.get(tc.page_index as usize)?;
                            if dst_id == src_id {
                                return None;
                            }
                            copies.push(crate::LogicalCopy {
                                kind,
                                anchor: crate::LogicalAnchor::Tail {
                                    index: tc.page_index,
                                    valid_tokens: tc.valid_tokens,
                                },
                                src: slot(&state.dir, src_id),
                                dst: slot(&state.dir, dst_id),
                            });
                        }
                    }
                }
            }
            Some(copies)
        })();

        let Some(copies) = build_copies else {
            let _ = state.dir.unpin_frontier_read(read_pin);
            if let Some(pin) = fork_pin {
                let _ = state.dir.unpin_prefix(pin);
            }
            return None;
        };

        let active = state.leases.get_mut(&lease).expect("validated lease");
        active.frontier_read = Some(read_pin);
        active.fork_page_pin = fork_pin;
        Some((plan, copies, chosen.tier))
    }

    /// Aborts and unpins an optional frontier read attached to `lease` after a
    /// load failure, leaving surviving full pages intact for clean replanning.
    pub fn abort_frontier_read_for_lease(&self, lease: LeaseId) -> bool {
        let mut state = self.state.lock();
        let Some(l) = state.leases.get_mut(&lease) else {
            return false;
        };
        let pin = l.frontier_read.take();
        let fork = l.fork_page_pin.take();
        let had_any = pin.is_some() || fork.is_some();
        if let Some(p) = pin {
            let _ = state.dir.unpin_frontier_read(p);
        }
        if let Some(p) = fork {
            let _ = state.dir.unpin_prefix(p);
        }
        if had_any {
            state.frontier_obs.optional_load_failures_recovered = state
                .frontier_obs
                .optional_load_failures_recovered
                .saturating_add(1);
        }
        had_any
    }

    /// Records an executed restore plan into local frontier observability metrics.
    pub fn record_executed_restore(
        &self,
        plan: &keel_scheduling::kv::RestorePlan,
        matched_pages: u32,
        frontier_tier: Option<pages::FrontierTier>,
    ) {
        self.state
            .lock()
            .frontier_obs
            .record_executed_restore(plan, matched_pages, frontier_tier);
    }

    /// Records a skipped optional frontier save reason.
    pub fn record_frontier_skip(&self, reason: keel_scheduling::metrics::FrontierSaveSkipReason) {
        self.state.lock().frontier_obs.record_skip(reason);
    }

    /// Returns a snapshot of local frontier observability metrics including live
    /// directory counters.
    pub fn frontier_metrics(&self) -> keel_scheduling::metrics::FrontierObservabilityMetrics {
        let state = self.state.lock();
        let mut obs = state.frontier_obs;
        obs.directory = state.dir.frontiers().metrics();
        obs
    }

    /// Returns pool stats for a registered local host frontier pool.
    pub fn frontier_pool_stats(
        &self,
        pool: pages::FrontierPoolId,
    ) -> Option<pages::FrontierPoolStats> {
        self.state.lock().dir.frontiers().pool_stats(pool)
    }

    /// Returns a copy of a searchable frontier record by ID.
    pub fn frontier_record(&self, id: pages::FrontierGroupId) -> Option<pages::FrontierRecord> {
        self.state.lock().dir.frontiers().get(id).cloned()
    }

    fn select_loads(
        &self,
        state: &State,
        keys: &[pages::PageKey],
        view: pages::LeaseView<'_>,
    ) -> Result<Vec<LoadPlan>, CacheError> {
        let own_ticket = view.ticket();
        let mut owned = view
            .loads()
            .iter()
            .filter(|load| Some(load.ticket) == own_ticket)
            .map(|load| load.page);
        let first = owned.next();
        let mut locations = pages::Locations::new();
        if let Some(first) = first {
            let end = owned.next_back().unwrap_or(first) + 1;
            if state.dir.locate(keys, first..end, &mut locations) != end - first {
                return Err(CacheError::NotCached);
            }
        }
        let mut candidates = Vec::new();
        let mut loads = Vec::with_capacity(view.loads().len());
        for load in view.loads() {
            let source = if Some(load.ticket) == own_ticket {
                candidates.clear();
                candidates.extend(
                    locations
                        .page((load.page - first.expect("owned load range")) as usize)
                        .iter()
                        .copied()
                        .filter(|s| state.dir.region_kind(s.region()) == Some(load.kind))
                        .map(|id| slot(&state.dir, id)),
                );
                let src = match &self.select {
                    Some(select) => select(&candidates).filter(|s| candidates.contains(s)),
                    None => candidates
                        .iter()
                        .copied()
                        .find(|&s| state.is_persistent(s))
                        .or_else(|| candidates.first().copied()),
                }
                .ok_or(CacheError::NotCached)?;
                LoadSource::Own(src)
            } else {
                LoadSource::Shared(
                    *state
                        .pending_loads
                        .get(&load.ticket)
                        .ok_or(CacheError::UnknownTicket)?,
                )
            };
            loads.push(LoadPlan {
                page: load.page,
                kind: KindId(load.kind.0),
                source,
                dst: slot(&state.dir, load.dst),
            });
        }
        Ok(loads)
    }
}

impl State {
    fn native_lease(&self, lease: LeaseId) -> Result<pages::LeaseId, CacheError> {
        self.leases
            .get(&lease)
            .map(|lease| lease.native)
            .ok_or(CacheError::UnknownLease)
    }

    fn id(&mut self) -> u64 {
        self.next_id = self
            .next_id
            .checked_add(1)
            .expect("cache handle space exhausted");
        self.next_id
    }

    fn add_pool(&mut self, spec: &PoolSpec) -> Result<PoolId, CacheError> {
        let quotas: Vec<_> = spec
            .quotas
            .iter()
            .map(|&(r, n)| (pages::RegionId(r.0), n))
            .collect();
        if spec.quotas.iter().any(|(r, _)| self.failed.contains(r)) {
            return Err(CacheError::Broken);
        }
        let class = match spec.class {
            PoolClass::Workspace => pages::PoolClass::Workspace,
            PoolClass::Persistent => pages::PoolClass::Persistent,
        };
        let pool = self.dir.add_pool(&pages::PoolSpec {
            class,
            quotas: &quotas,
            next: spec.next.map(|p| pages::PoolId(p.0)),
        })?;
        self.pools.push(spec.class);
        Ok(PoolId(pool.0))
    }

    fn is_persistent(&self, slot: SlotRef) -> bool {
        match self.dir.slot_state(pages_slot(slot)) {
            Some(pages::SlotState::Holds { pool, .. }) => {
                self.pools[pool.0 as usize] == PoolClass::Persistent
            }
            _ => false,
        }
    }

    fn tables(
        &self,
        view: pages::LeaseView<'_>,
        kind_ids: impl Iterator<Item = KindId>,
        last: Option<usize>,
    ) -> Vec<Vec<SlotRef>> {
        kind_ids
            .map(|kind| {
                let table = view.table(pages_kind(kind)).expect("EveryPage table");
                let start = last.map_or(0, |len| table.len() - len);
                table[start..]
                    .iter()
                    .copied()
                    .map(|id| slot(&self.dir, id))
                    .collect()
            })
            .collect()
    }
}

impl LocalCache {
    fn wake(&self) {
        self.wakers.lock().retain(|w| {
            if let Some(w) = w.upgrade() {
                w.notify();
                true
            } else {
                false
            }
        });
    }
}

impl CacheControl for LocalCache {
    fn workspace_owner(&self) -> &std::sync::Arc<()> {
        &self.workspace_owner
    }

    fn configure_schema(&self, caps: &Capabilities) -> Result<(), CacheError> {
        if Domain::of(caps) != self.domain {
            return Err(CacheError::Domain);
        }
        let mut state = self.state.lock();
        let arenas: Vec<_> = caps
            .kv_kinds
            .iter()
            .map(|k| ArenaConfig::from_caps(caps, k.id))
            .collect();
        if (!state.arenas.is_empty() && state.arenas != arenas)
            || state
                .contracts
                .iter()
                .any(|prior| !caps.shares_prefix_domain(prior))
        {
            return Err(CacheError::Domain);
        }
        if !state
            .contracts
            .iter()
            .any(|prior| caps.same_prefix_layout(prior))
        {
            state.contracts.push(caps.clone());
        }
        state.arenas = arenas;
        Ok(())
    }

    fn checkpoint_positions(&self, scope: u128, format: u128, max: u64) -> Vec<u64> {
        self.state
            .lock()
            .dir
            .checkpoint_positions(scope, format, max)
            .take(32)
            .collect()
    }

    fn commit_span(&self, lease: LeaseId, grant: SlotRef) -> Result<(), CacheError> {
        let mut state = self.state.lock();
        let native = state.native_lease(lease)?;
        let id = pages_slot(grant);
        let span = grant.span.ok_or(CacheError::Broken)?;
        let k = state
            .dir
            .region_kind(id.region())
            .ok_or(CacheError::Broken)?;
        let cfg = state
            .arenas
            .get(k.0 as usize)
            .copied()
            .flatten()
            .ok_or(CacheError::Broken)?;
        let current = state.dir.span(id).ok_or(CacheError::Broken)?;
        if current.offset != span.offset
            || (cfg.aligned_payload && !span.len.is_multiple_of(cfg.align))
        {
            return Err(CacheError::Broken);
        }
        Ok(state
            .dir
            .commit_span(native, id, span.generation, span.len)?)
    }

    fn retain_checkpoint(
        &self,
        lease: LeaseId,
        key: CheckpointKey,
        keys: &[Key],
        states: &[(KindId, SlotRef)],
    ) -> Result<(), CacheError> {
        let mut state = self.state.lock();
        if !state.frontier_pools.is_empty() {
            // Dedicated host frontier pools replace GPU workspace checkpoint retention.
            return Ok(());
        }
        let l = state.leases.get(&lease).ok_or(CacheError::UnknownLease)?;
        let (native, parent) = (l.native, l.restoring.as_ref().map(|r| r.1));
        let mut slots = Vec::new();
        for k in self.domain.kinds_with(Coverage::Handoff) {
            let s = states
                .iter()
                .find(|(kind, _)| *kind == k)
                .ok_or(CacheError::Broken)?
                .1;
            let id = pages_slot(s);
            if state.dir.region_kind(id.region()) != Some(pages_kind(k)) {
                return Err(CacheError::Broken);
            }
            slots.push(id);
        }
        let independent = self.domain.kinds_with(Coverage::EveryPage).next().is_none();
        state
            .dir
            .checkpoint(native, key, keys, &slots, independent, parent)?;
        Ok(())
    }

    fn domain(&self) -> &Domain {
        &self.domain
    }

    fn subscribe(&self, waker: std::sync::Weak<keel_engine_protocol::Notifier>) {
        self.wakers.lock().push(waker);
    }

    fn mapping_generation(&self, region: RegionId) -> Option<u64> {
        self.state
            .lock()
            .dir
            .mapping_generation(keel_pages::RegionId(region.0))
    }

    fn exclude_extent(&self, region: RegionId, range: std::ops::Range<u32>) -> Option<u64> {
        self.state
            .lock()
            .dir
            .exclude_extent(keel_pages::RegionId(region.0), range)
    }

    fn extent_drained(&self, region: RegionId, generation: u64) -> bool {
        self.state
            .lock()
            .dir
            .extent_drained(keel_pages::RegionId(region.0), generation)
    }
    fn include_extent(&self, region: RegionId, generation: u64, fenced: bool) -> Option<u64> {
        self.state
            .lock()
            .dir
            .include_extent(keel_pages::RegionId(region.0), generation, fenced)
    }

    fn add_region(&self, kind: KindId, slots: u32) -> Result<RegionId, CacheError> {
        let mut state = self.state.lock();
        let id = state.dir.add_region(pages_kind(kind), slots)?;
        if let Some(Some(config)) = state.arenas.get(kind.0 as usize).copied() {
            config.configure(&mut state.dir, id, slots, false)?;
        }
        Ok(RegionId(id.0))
    }

    fn add_pool(&self, spec: &PoolSpec) -> Result<PoolId, CacheError> {
        self.state.lock().add_pool(spec)
    }

    fn add_workspace(&self, spec: &WorkspaceSpec) -> Result<Workspace, CacheError> {
        if spec.kinds.len() != self.domain.kinds.len() {
            return Err(CacheError::Domain);
        }
        let mut state = self.state.lock();
        if let Some(next) = spec.next
            && state.pools.get(next.0 as usize) != Some(&PoolClass::Persistent)
        {
            return Err(CacheError::Config(
                "workspace destination must be a persistent pool".into(),
            ));
        }
        let mut regions = Vec::with_capacity(spec.kinds.len());
        let result = (|| {
            for (i, &slots) in spec.kinds.iter().enumerate() {
                let region = state.dir.add_region(pages::KindId(i as u16), slots)?;
                regions.push(RegionId(region.0));
                if let Some(Some(config)) = state.arenas.get(i).copied() {
                    config.configure(&mut state.dir, region, slots, true)?;
                }
            }
            state.add_pool(&PoolSpec {
                class: PoolClass::Workspace,
                quotas: regions
                    .iter()
                    .copied()
                    .zip(spec.kinds.iter().copied())
                    .collect(),
                next: spec.next,
            })
        })();
        let pool = match result {
            Ok(pool) => pool,
            Err(error) => {
                for region in regions {
                    state.failed.insert(region);
                    state.dir.fail_region(pages::RegionId(region.0));
                }
                return Err(error);
            }
        };
        Ok(Workspace { pool, regions })
    }

    fn fail_regions(&self, regions: &[RegionId]) -> FailReport {
        let mut state = self.state.lock();
        let mut report = FailReport::default();
        for &region in regions {
            if state.dir.region_kind(pages::RegionId(region.0)).is_none() {
                continue;
            }
            state.failed.insert(region);
            let failed = state.dir.fail_region(pages::RegionId(region.0));
            report.copies_lost += failed.copies_lost;
            report.pages_removed += failed.pages_removed;
            report.leases_broken += failed.leases_broken;
        }
        self.wake();
        report
    }

    fn admit(&self, req: &AdmitReq<'_>) -> Result<Admitted, CacheError> {
        let mut need = pages::KindSet::new();
        for &kind in req.need {
            if self
                .domain
                .kinds
                .get(kind.0 as usize)
                .is_none_or(|(_, c)| *c != Coverage::Boundary)
            {
                return Err(CacheError::Operation(
                    "required kind must be Boundary".into(),
                ));
            }
            need.insert(pages_kind(kind));
        }
        let keys = req.keys;
        let mut state = self.state.lock();
        let used = match req.use_pages {
            Use::Best { max } => {
                state
                    .dir
                    .query(&keys[..keys.len().min(max as usize)], need)
                    .usable
            }
            Use::Exactly(n) => {
                let prefix = keys.get(..n as usize).ok_or(CacheError::NotCached)?;
                if state.dir.query(prefix, need).usable != n {
                    return Err(CacheError::NotCached);
                }
                n
            }
        };
        let new_pages = match req.new_pages {
            PageGrant::Additional(n) => n,
            PageGrant::Total(n) => n.saturating_sub(used),
        };
        let mut private: Vec<_> = req
            .private
            .iter()
            .map(|&(k, n)| (pages_kind(k), n))
            .collect();
        if let Some(s) = req.snapshots {
            let count = s.slots(used, used.saturating_add(new_pages));
            private.extend(
                self.domain
                    .kinds_with(Coverage::Boundary)
                    .map(|k| (pages_kind(k), count)),
            );
        }
        let native = state.dir.admit(&pages::Admit {
            keys,
            use_pages: used,
            need,
            workspace: pages::PoolId(req.workspace.0),
            new_pages,
            private: &private,
            accounted: req.accounted,
        })?;
        let independent = self.domain.kinds_with(Coverage::EveryPage).next().is_none();
        let grant = req.checkpoint.and_then(|keys| {
            restore(
                &mut state.dir,
                native,
                keys.iter().copied(),
                used,
                self.domain.page_tokens,
                independent,
            )
        });
        let view = state.dir.lease(native).expect("fresh lease");
        let usage = view.usage();
        let native_ticket = view.ticket();
        let loads = match self.select_loads(&state, keys, view) {
            Ok(loads) => loads,
            Err(error) => {
                if let Some(ticket) = native_ticket {
                    state.dir.finish(ticket, false)?;
                }
                if let Some(grant) = grant {
                    let _ = state.dir.finish_checkpoint_read(grant.read);
                }
                state.dir.release(native)?;
                return Err(error);
            }
        };
        let tables = state.tables(view, self.domain.kinds_with(Coverage::EveryPage), None);
        let boundary = view
            .boundary()
            .iter()
            .map(|&(k, s)| (KindId(k.0), slot(&state.dir, s)))
            .collect();
        let mut private: Vec<_> = view
            .private()
            .iter()
            .map(|&s| {
                let kind = state
                    .dir
                    .region_kind(s.region())
                    .expect("private slot's region");
                (KindId(kind.0), slot(&state.dir, s))
            })
            .collect();
        let mut restore_loads = Vec::new();
        let mut restore_pos = None;
        let restoring = grant.map(|g| {
            state.checkpoint_grants = state.checkpoint_grants.saturating_add(1);
            restore_pos = Some(g.position);
            for (kind, anchor, src, dst) in g.copies {
                let src = slot(&state.dir, src);
                let dst = slot(&state.dir, dst);
                if let Some(s) = src.span
                    && let Some((_, p)) = private.iter_mut().find(|(_, p)| *p == dst)
                    && let Some(dest) = &mut p.span
                {
                    dest.len = s.len;
                }
                restore_loads.push(crate::LogicalCopy {
                    kind,
                    anchor,
                    src,
                    dst,
                });
            }
            (g.read, g.parent)
        });
        let lease = LeaseId(state.id());
        let ticket = native_ticket.map(|id| {
            let ticket = TicketId(state.id());
            let sources = loads
                .iter()
                .filter_map(|l| match l.source {
                    LoadSource::Own(src) => Some(src.region),
                    LoadSource::Shared(_) => None,
                })
                .collect();
            state.pending_loads.insert(id, ticket);
            state.loads.insert(
                ticket,
                LoadTicket {
                    state: LoadState::Pending {
                        native: id,
                        sources,
                    },
                    users: 0,
                },
            );
            ticket
        });
        let tickets: HashSet<_> = ticket
            .into_iter()
            .chain(loads.iter().filter_map(|l| match l.source {
                LoadSource::Shared(id) => Some(id),
                LoadSource::Own(_) => None,
            }))
            .collect();
        for id in &tickets {
            state.loads.get_mut(id).expect("admitted load").users += 1;
        }
        state.leases.insert(
            lease,
            Lease {
                native,
                tickets,
                restoring,
                frontier_read: None,
                fork_page_pin: None,
                prompt_full_pages: 0,
            },
        );
        Ok(Admitted {
            restore_loads,
            restore_pos,
            restore_plan: None,
            lease,
            pages: used,
            tables,
            boundary,
            private,
            loads,
            ticket,
            usage,
        })
    }

    fn grow(&self, lease: LeaseId, count: u32) -> Result<Vec<Vec<SlotRef>>, CacheError> {
        let mut state = self.state.lock();
        let lease = state.native_lease(lease)?;
        state.dir.grow(lease, count)?;
        let view = state.dir.lease(lease).expect("live lease");
        Ok(state.tables(
            view,
            self.domain.kinds_with(Coverage::EveryPage),
            Some(count as usize),
        ))
    }

    fn alloc_private(
        &self,
        lease: LeaseId,
        kind: KindId,
        n: u32,
    ) -> Result<Vec<SlotRef>, CacheError> {
        let mut state = self.state.lock();
        let lease = state.native_lease(lease)?;
        state.dir.alloc_private(lease, pages_kind(kind), n)?;
        let private = state.dir.lease(lease).expect("live lease").private();
        Ok(private[private.len() - n as usize..]
            .iter()
            .copied()
            .map(|id| slot(&state.dir, id))
            .collect())
    }

    fn release_private(&self, lease: LeaseId, kind: KindId) -> Result<usize, CacheError> {
        let mut state = self.state.lock();
        let lease = state.native_lease(lease)?;
        Ok(state.dir.release_private(lease, Some(pages_kind(kind)))?)
    }

    fn seal(&self, lease: LeaseId, key: Key, boundary: &[SlotRef]) -> Result<(), CacheError> {
        let mut state = self.state.lock();
        let lease = state.native_lease(lease)?;
        let mut extra = Vec::with_capacity(boundary.len());
        for &s in boundary {
            let id = pages_slot(s);
            let kind = state
                .dir
                .region_kind(id.region())
                .ok_or(CacheError::Broken)?;
            if self.domain.kinds[kind.0 as usize].1 != Coverage::Boundary {
                return Err(CacheError::Operation(
                    "only Boundary slots may be sealed".into(),
                ));
            }
            extra.push(id);
        }
        Ok(state.dir.seal(lease, key, &extra)?)
    }

    fn set_lease_prompt_full_pages(&self, lease: LeaseId, prompt_full_pages: u32) {
        if let Some(entry) = self.state.lock().leases.get_mut(&lease) {
            entry.prompt_full_pages = prompt_full_pages;
        }
    }

    fn seal_range(
        &self,
        lease: LeaseId,
        start_depth: u32,
        predecessor: Option<Key>,
        predecessor_incarnation: Option<u64>,
        pages: &[(Key, &[SlotRef])],
        canonical: bool,
    ) -> SealProgress {
        let mut state = self.state.lock();
        let Ok(native) = state.native_lease(lease) else {
            return SealProgress {
                depth: 0,
                key: None,
                incarnation: 0,
                rejected_at: Some((start_depth, SealReject::UnknownLease)),
            };
        };
        let mut converted: Vec<(Key, Vec<pages::SlotId>)> = Vec::with_capacity(pages.len());
        for (i, &(k, boundary)) in pages.iter().enumerate() {
            let mut extra = Vec::with_capacity(boundary.len());
            for &s in boundary {
                let id = pages_slot(s);
                let Some(kind) = state.dir.region_kind(id.region()) else {
                    let cur = state
                        .dir
                        .lease_seal_progress(native)
                        .unwrap_or(SealProgress {
                            depth: 0,
                            key: None,
                            incarnation: 0,
                            rejected_at: None,
                        });
                    return SealProgress {
                        rejected_at: Some((start_depth + i as u32, SealReject::InvalidSlot)),
                        ..cur
                    };
                };
                if self.domain.kinds[kind.0 as usize].1 != Coverage::Boundary {
                    let cur = state
                        .dir
                        .lease_seal_progress(native)
                        .unwrap_or(SealProgress {
                            depth: 0,
                            key: None,
                            incarnation: 0,
                            rejected_at: None,
                        });
                    return SealProgress {
                        rejected_at: Some((start_depth + i as u32, SealReject::InvalidSlot)),
                        ..cur
                    };
                }
                extra.push(id);
            }
            converted.push((k, extra));
        }
        let slice: Vec<(Key, &[pages::SlotId])> =
            converted.iter().map(|(k, v)| (*k, v.as_slice())).collect();
        let before_depth = state.dir.lease(native).map_or(0, |v| v.depth());
        let progress = state.dir.seal_range(
            native,
            start_depth,
            predecessor,
            predecessor_incarnation,
            &slice,
            canonical,
        );
        let prompt_full = state.leases.get(&lease).map_or(0, |l| l.prompt_full_pages);
        let gen_before = before_depth.max(prompt_full);
        if progress.depth > gen_before {
            state.frontier_obs.generated_pages_sealed = state
                .frontier_obs
                .generated_pages_sealed
                .saturating_add(u64::from(progress.depth - gen_before));
        }
        progress
    }

    fn loaded(&self, ticket: TicketId, ok: bool) -> Result<(), CacheError> {
        let mut state = self.state.lock();
        let Some(LoadTicket {
            state: LoadState::Pending { native, sources },
            ..
        }) = state.loads.get(&ticket)
        else {
            return Err(CacheError::UnknownTicket);
        };
        let broken = sources.iter().any(|r| state.failed.contains(r));
        let native = *native;
        let ready = state.dir.finish_checked(native, ok && !broken)?;
        state.pending_loads.remove(&native);
        let std::collections::hash_map::Entry::Occupied(mut entry) = state.loads.entry(ticket)
        else {
            return Err(CacheError::UnknownTicket);
        };
        if entry.get().users == 0 {
            entry.remove();
        } else {
            entry.get_mut().state = LoadState::Finished { ok: ready };
        }
        self.wake();
        if ok && !ready {
            return Err(CacheError::Broken);
        }
        Ok(())
    }

    fn shared_load_pending(&self, lease: LeaseId, own: Option<TicketId>) -> bool {
        let state = self.state.lock();
        state.leases.get(&lease).is_some_and(|l| {
            l.tickets.iter().any(|id| {
                Some(*id) != own
                    && state
                        .loads
                        .get(id)
                        .is_some_and(|load| matches!(load.state, LoadState::Pending { .. }))
            })
        })
    }

    fn load_status(&self, lease: LeaseId) -> LoadStatus {
        let state = self.state.lock();
        let Some(lease) = state.leases.get(&lease) else {
            return LoadStatus::Failed;
        };
        let Some(view) = state.dir.lease(lease.native) else {
            return LoadStatus::Failed;
        };
        if view.broken() || view.load_failed() {
            return LoadStatus::Failed;
        }
        let mut status = LoadStatus::Ready;
        for id in &lease.tickets {
            let Some(load) = state.loads.get(id) else {
                return LoadStatus::Failed;
            };
            match load.state {
                LoadState::Pending { .. } => status = LoadStatus::Waiting,
                LoadState::Finished { ok: false } => return LoadStatus::Failed,
                LoadState::Finished { ok: true } => {}
            }
        }
        status
    }

    fn lease_usage(&self, lease: LeaseId) -> Option<Usage> {
        let state = self.state.lock();
        state
            .dir
            .lease(state.native_lease(lease).ok()?)
            .map(|lease| lease.usage())
    }

    fn release(&self, lease: LeaseId) -> Result<Usage, CacheError> {
        let mut state = self.state.lock();
        let native = state.native_lease(lease)?;
        let usage = state.dir.release(native)?;
        let released = state
            .leases
            .remove(&lease)
            .ok_or(CacheError::UnknownLease)?;
        let old_ckpt = released.restoring.map(|(read, _)| read);
        let old_read = released.frontier_read;
        let old_fork = released.fork_page_pin;
        if let Some(read) = old_ckpt {
            let _ = state.dir.finish_checkpoint_read(read);
        }
        if let Some(pin) = old_read {
            let _ = state.dir.unpin_frontier_read(pin);
        }
        if let Some(pin) = old_fork {
            let _ = state.dir.unpin_prefix(pin);
        }
        // Drain all references even if one ticket is inconsistent. Pending
        // transfers retain their physical fence until completion.
        let mut consistent = true;
        for id in released.tickets {
            let std::collections::hash_map::Entry::Occupied(mut entry) = state.loads.entry(id)
            else {
                consistent = false;
                continue;
            };
            let load = entry.get_mut();
            if let Some(users) = load.users.checked_sub(1) {
                load.users = users;
            } else {
                consistent = false;
            }
            if load.users == 0 && matches!(load.state, LoadState::Finished { .. }) {
                entry.remove();
            }
        }
        self.wake();
        if consistent {
            Ok(usage)
        } else {
            Err(CacheError::Broken)
        }
    }

    fn reclaim(&self, req: &ReclaimReq) -> Reclaim {
        let mut state = self.state.lock();
        if state.pools.get(req.pool.0 as usize).is_none()
            || self.domain.kinds.get(req.kind.0 as usize).is_none()
        {
            return Reclaim::default();
        }
        let mut moves = Vec::new();
        let result = state.dir.reclaim(
            &pages::Reclaim {
                pool: pages::PoolId(req.pool.0),
                kind: pages_kind(req.kind),
                target_free: req.target_free,
                max_nodes: req.max_nodes,
            },
            &mut moves,
        );
        let mut tickets = HashMap::new();
        let moves = moves
            .into_iter()
            .map(|m| {
                let ticket = *tickets.entry(m.ticket).or_insert_with(|| {
                    let id = TicketId(state.id());
                    state.moves.insert(id, m.ticket);
                    id
                });
                MovePlan {
                    ticket,
                    kind: KindId(m.kind.0),
                    page: m.page,
                    src: slot(&state.dir, m.src),
                    dst: slot(&state.dir, m.dst),
                }
            })
            .collect();
        Reclaim {
            moves,
            nodes: result.nodes,
            freed: result.freed,
            pages_removed: result.pages_removed,
            blocked: result.blocked.map(|id| PoolId(id.0)),
        }
    }

    fn moved(&self, ticket: TicketId, ok: bool) -> Result<(), CacheError> {
        let mut state = self.state.lock();
        let native = *state.moves.get(&ticket).ok_or(CacheError::UnknownTicket)?;
        state.dir.finish(native, ok)?;
        state.moves.remove(&ticket);
        self.wake();
        Ok(())
    }

    fn has_frontier_pools(&self) -> bool {
        LocalCache::has_frontier_pools(self)
    }

    fn plan_local_frontier_restore(
        &self,
        lease: LeaseId,
        caps: &Capabilities,
        tenant: &[u8],
        tokens: &[u32],
        page_keys: &[Key],
        media: &[keel_scheduling::prefix::MediaInput],
        matched_pages: u32,
    ) -> Option<(
        keel_scheduling::kv::RestorePlan,
        Vec<crate::LogicalCopy>,
        Option<keel_pages::FrontierTier>,
    )> {
        let (plan, copies, tier) = self.plan_and_pin_frontier_restore(
            lease,
            caps,
            tenant,
            tokens,
            page_keys,
            media,
            matched_pages,
        )?;
        Some((plan, copies, Some(tier)))
    }

    fn complete_local_frontier_read(
        &self,
        lease: LeaseId,
        plan: Option<&keel_scheduling::kv::RestorePlan>,
        matched_pages: u32,
        tier: Option<keel_pages::FrontierTier>,
        ok: bool,
        payload_bytes: u64,
    ) {
        if ok {
            if let Some(p) = plan {
                self.record_executed_restore(p, matched_pages, tier);
                let mut state = self.state.lock();
                state.frontier_obs.transferred_payload_bytes = state
                    .frontier_obs
                    .transferred_payload_bytes
                    .saturating_add(payload_bytes);
            }
        } else {
            self.abort_frontier_read_for_lease(lease);
        }
    }

    fn reserve_local_frontier_capture(
        &self,
        caps: &Capabilities,
        point: keel_pages::FrontierPoint,
        epoch: u64,
        position: u64,
        required_sealed_depth: u32,
        tail_len: u32,
        tail_slots: &[(KindId, SlotRef)],
        state_slots: &[(KindId, SlotRef)],
        page_keys: &[Key],
        tokens: &[u32],
        media: &[keel_scheduling::prefix::MediaInput],
        tenant: &[u8],
        intervals: keel_pages::GroupIntervals,
        residual: keel_pages::ResidualValidity,
    ) -> Option<(
        keel_pages::FrontierReservation,
        Vec<crate::LogicalCopy>,
        keel_pages::FrontierCommit,
    )> {
        if !self.has_frontier_pools() || state_slots.is_empty() {
            return None;
        }
        let policy = keel_scheduling::kv::RestorePolicy::from_caps(caps);
        let resume = keel_scheduling::kv::ResumeInput::new(caps, tenant, tokens, page_keys, media);
        let tp_layout = keel_scheduling::kv::frontier_tp_layout(caps);
        let req = pages::ReserveFrontierReq {
            point,
            scope: resume.scope,
            format: resume.format,
            tp_layout,
            position,
            epoch,
            preferred_tier: pages::FrontierRouteTier::HostLocal,
            preferred_node: Some(pages::FrontierNodeId(0)),
            allow_host_pool_fallback: true,
        };
        let reservation = match self.reserve_frontier(req).ok()? {
            pages::ReserveFrontierOutcome::Reserved(r) => r,
            pages::ReserveFrontierOutcome::Skipped(_) => return None,
        };
        if self.mark_frontier_writing(reservation).is_err() {
            let _ = self.abort_frontier_write(reservation, true);
            return None;
        }
        let Some((snap_dsts, tail_dsts)) = self.frontier_slot_locations(
            reservation.alloc.pool,
            reservation.alloc.slot,
            tail_len > 0,
        ) else {
            let _ = self.abort_frontier_write(reservation, true);
            return None;
        };
        let (primary_anchor, anchors_vec, witnesses) = {
            let state = self.state.lock();
            match keel_scheduling::kv::build_frontier_anchors_and_witnesses(
                |k| state.dir.page_incarnation(k),
                resume.scope,
                resume.format,
                caps.page_tokens,
                policy.max_window(),
                tokens,
                page_keys,
                media,
                position,
            ) {
                Some(v) => v,
                None => {
                    drop(state);
                    let _ = self.abort_frontier_write(reservation, true);
                    return None;
                }
            }
        };
        let mut copies = Vec::with_capacity(state_slots.len() + tail_slots.len());
        for &(kind, src) in state_slots {
            let Some(&(_, dst)) = snap_dsts.iter().find(|&&(k, _)| k == kind) else {
                let _ = self.abort_frontier_write(reservation, true);
                return None;
            };
            copies.push(crate::LogicalCopy {
                kind,
                anchor: crate::LogicalAnchor::State { position },
                src,
                dst,
            });
        }
        if tail_len > 0 {
            for &(kind, src) in tail_slots {
                let Some(&(_, dst)) = tail_dsts.iter().find(|&&(k, _)| k == kind) else {
                    let _ = self.abort_frontier_write(reservation, true);
                    return None;
                };
                copies.push(crate::LogicalCopy {
                    kind,
                    anchor: crate::LogicalAnchor::Tail {
                        index: required_sealed_depth,
                        valid_tokens: tail_len,
                    },
                    src,
                    dst,
                });
            }
        }
        if copies.is_empty() {
            let _ = self.abort_frontier_write(reservation, true);
            return None;
        }
        let expected_ranks = tp_layout.rank_count;
        let group_bytes = {
            let state = self.state.lock();
            state
                .dir
                .frontiers()
                .pool_stats(reservation.alloc.pool)
                .map_or(1, |s| s.group_bytes)
        };
        let commit = pages::FrontierCommit {
            position,
            page_tokens: caps.page_tokens,
            tail_len,
            primary_anchor,
            indexed_anchors: anchors_vec.into_iter().collect(),
            intervals,
            residual,
            witnesses,
            expected_ranks,
            completed_ranks: expected_ranks,
            component_receipts_complete: true,
            writer_fenced: true,
            payload_bytes: group_bytes.max(1),
        };
        Some((reservation, copies, commit))
    }

    fn begin_local_spill(
        &self,
        pool: pages::FrontierPoolId,
    ) -> Option<(pages::FrontierMoveId, Vec<crate::LogicalCopy>)> {
        let mut state = self.state.lock();
        let grant = state.dir.frontiers_mut().begin_spill(pool)?;
        let parts = (|| {
            let src = state.frontier_pools.get(&grant.src.pool)?;
            let dst = state.frontier_pools.get(&grant.dst.pool)?;
            keel_scheduling::kv::frontier_move_parts(
                state.dir.frontiers().get(grant.group)?,
                (&src.snapshot_regions, &src.tail_regions),
                (&dst.snapshot_regions, &dst.tail_regions),
            )
        })();
        let Some(parts) = parts else {
            let _ = state.dir.abort_frontier_move(grant.move_id, true, true);
            return None;
        };
        let copies = parts
            .into_iter()
            .map(|(kind, anchor, from, to)| crate::LogicalCopy {
                kind,
                anchor,
                src: SlotRef {
                    region: from,
                    index: grant.src.slot,
                    span: None,
                },
                dst: SlotRef {
                    region: to,
                    index: grant.dst.slot,
                    span: None,
                },
            })
            .collect();
        Some((grant.move_id, copies))
    }

    fn finish_local_spill(&self, id: pages::FrontierMoveId, ok: bool) {
        let mut state = self.state.lock();
        if ok {
            let _ = state.dir.commit_frontier_move(id, true, true);
        } else {
            let _ = state.dir.abort_frontier_move(id, true, true);
        }
    }

    fn finish_local_frontier_capture(
        &self,
        lease: LeaseId,
        reservation: keel_pages::FrontierReservation,
        commit: Option<keel_pages::FrontierCommit>,
        _required_sealed_depth: u32,
        ok: bool,
    ) {
        if ok && let Some(c) = commit {
            if self.commit_frontier(Some(lease), reservation, c).is_err() {
                let _ = self.abort_frontier_write(reservation, true);
            }
        } else {
            let _ = self.abort_frontier_write(reservation, true);
        }
    }
}

#[test]
fn missing_load_cannot_report_ready_or_prevent_lease_cleanup() {
    let cache = LocalCache::new(Domain {
        cache_compat: 1,
        page_tokens: 16,
        kinds: vec![("kv".into(), Coverage::EveryPage)],
    });
    let workspace = cache
        .add_workspace(&WorkspaceSpec {
            kinds: vec![4],
            next: None,
        })
        .unwrap()
        .pool;
    let lease = cache
        .admit(&AdmitReq {
            checkpoint: None,
            workspace,
            keys: &[],
            use_pages: Use::Exactly(0),
            need: &[],
            new_pages: PageGrant::Total(1),
            private: &[],
            snapshots: None,
            accounted: 0,
        })
        .unwrap()
        .lease;
    cache
        .state
        .lock()
        .leases
        .get_mut(&lease)
        .unwrap()
        .tickets
        .insert(TicketId(99));
    assert!(matches!(cache.load_status(lease), LoadStatus::Failed));
    assert!(!cache.shared_load_pending(lease, None));
    assert!(matches!(cache.release(lease), Err(CacheError::Broken)));
    assert_eq!(cache.available(workspace, KindId(0)), 4);
    cache.check_invariants().unwrap();
}
