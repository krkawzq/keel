//! Incremental prefix backup, relocation and evacuation.
mod plan;
pub use plan::{CacheMigrationPolicy, MigrationPreview, MigrationTargetView, RegionPreview};

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use keel_engine_protocol::KindId;

use crate::cache::{ClusterCache, MigrationBatch, ReclaimPlan};
use crate::cluster::ClusterState;
use crate::ids::{
    CacheDomain, CacheTier, KvMigrationProgress, KvMigrationSpec, MigrationMode,
    MigrationTargetPolicy, NodeId, PoolId, RegionId, TicketId,
};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct RegionMigrationState {
    region: RegionId,
    domain: CacheDomain,
    kind: KindId,
    tier: CacheTier,
    slot_bytes: u64,
    ranks: u64,
    was_draining: bool,
    missed_target: bool,
    cursor: u32,
    pass_done: bool,
    saw_pinned: bool,
}

#[derive(Debug)]
struct Flight {
    count: u64,
    tier: CacheTier,
    bytes: u64,
}

#[derive(Debug)]
struct NodeMigrationTask {
    spec: KvMigrationSpec,
    regions: Vec<RegionMigrationState>,
    progress: KvMigrationProgress,
    started: Instant,
    wake: Option<Instant>,
    verified_region: usize,
    verified_slot: u32,
    final_pass_started: bool,
    saw_active_requests: bool,
    in_flight: HashMap<TicketId, Flight>,
}

impl NodeMigrationTask {
    fn elapsed(&self) -> u64 {
        self.started.elapsed().as_millis().min(u128::from(u64::MAX)) as u64
    }

    fn progress(&self) -> KvMigrationProgress {
        let mut status = self.progress.clone();
        status.in_flight_batches = self.in_flight.len();
        if status.active || !self.in_flight.is_empty() {
            status.elapsed_ms = self.elapsed();
        }
        status.regions_done = self.regions.iter().filter(|r| r.pass_done).count() as u32;
        status
    }

    fn finish(&mut self) {
        self.progress.active = false;
        self.progress.elapsed_ms = self.elapsed();
        self.wake = None;
    }

    fn final_pass(&mut self) -> bool {
        if self.final_pass_started || self.spec.mode != MigrationMode::Evacuate {
            return false;
        }
        self.final_pass_started = true;
        let mut revisit = false;
        for r in &mut self.regions {
            if r.saw_pinned || self.saw_active_requests {
                r.cursor = 0;
                r.pass_done = false;
                r.saw_pinned = false;
                revisit = true;
            }
        }
        revisit
    }

    fn options(&self, region: &RegionMigrationState) -> keel_pages::MigrationOptions {
        let spec = &self.spec;
        let remaining = spec
            .max_in_flight_bytes
            .unwrap_or(u64::MAX)
            .saturating_sub(self.progress.in_flight_bytes);
        let batch_limit = spec.max_batch_bytes.unwrap_or(u64::MAX);
        // Limit bursts to one second or one complete slot, whichever is larger.
        let burst = spec
            .bandwidth_bytes_per_sec
            .map_or(u64::MAX, |n| n.max(region.slot_bytes));
        keel_pages::MigrationOptions {
            copy: spec.mode == MigrationMode::Copy,
            strict_target: spec.target_pool.is_some()
                || spec.target_node.is_some()
                || spec.target_policy != MigrationTargetPolicy::AutoFallback,
            source_pool: None,
            slot_bytes: region.slot_bytes,
            ranks: region.ranks,
            max_bytes: batch_limit.min(remaining).min(burst),
            max_tickets: (spec.max_in_flight_batches - self.in_flight.len()).min(u32::MAX as usize)
                as u32,
        }
    }

    fn schedule(&mut self, r: usize, batch: &MigrationBatch) -> u64 {
        let region = &self.regions[r];
        let bytes = batch
            .copies
            .iter()
            .map(|c| {
                c.src
                    .span
                    .map_or(region.slot_bytes, |s| s.len.saturating_mul(region.ranks))
            })
            .fold(0u64, u64::saturating_add);
        let count = batch.copies.len() as u64;
        self.progress.moves_scheduled += count;
        self.progress.bytes_scheduled = self.progress.bytes_scheduled.saturating_add(bytes);
        self.progress.in_flight_bytes += bytes;
        self.in_flight.insert(
            batch.ticket,
            Flight {
                count,
                tier: region.tier,
                bytes,
            },
        );
        bytes
    }
}

#[derive(Debug, Default)]
pub struct MigrationStepOutput {
    pub batches: Vec<MigrationBatch>,
    pub blocked_reclaim: Vec<(ReclaimPlan, Option<u64>)>,
}

#[derive(Default)]
pub struct KvMigrationManager {
    tasks: BTreeMap<NodeId, NodeMigrationTask>,
    ticket_to_node: HashMap<TicketId, NodeId>,
    pub(crate) policy: Option<Box<dyn CacheMigrationPolicy>>,
}

impl KvMigrationManager {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn next_deadline(&self) -> Option<Instant> {
        self.tasks.values().filter_map(|t| t.wake).min()
    }

    pub fn start_node_migration(
        &mut self,
        node_id: NodeId,
        spec: KvMigrationSpec,
        cluster: &ClusterState,
        cache: &ClusterCache,
    ) -> KvMigrationProgress {
        if let Some(task) = self.tasks.get(&node_id)
            && (task.progress.active || !task.in_flight.is_empty())
        {
            return task.progress();
        }
        let regions = plan::sources(cluster, cache, node_id, &spec);
        let progress = KvMigrationProgress {
            mode: spec.mode,
            target_node: spec.target_node,
            target_pool: spec.target_pool,
            max_tier: spec.max_tier,
            target_policy: spec.target_policy,
            active: !regions.is_empty(),
            regions_total: regions.len() as u32,
            bytes_known: regions.iter().all(|r| r.slot_bytes > 0),
            ..Default::default()
        };
        self.tasks.insert(
            node_id,
            NodeMigrationTask {
                spec,
                regions,
                progress: progress.clone(),
                started: Instant::now(),
                wake: None,
                verified_region: 0,
                verified_slot: 0,
                final_pass_started: false,
                saw_active_requests: false,
                in_flight: HashMap::new(),
            },
        );
        progress
    }

    pub(crate) fn evacuation_regions(&self, node: NodeId) -> impl Iterator<Item = RegionId> + '_ {
        self.tasks
            .get(&node)
            .into_iter()
            .flat_map(|t| t.regions.iter().map(|r| r.region))
    }

    pub(crate) fn selected(&self, node_id: NodeId) -> Vec<RegionId> {
        self.tasks
            .get(&node_id)
            .into_iter()
            .filter(|t| t.spec.mode == MigrationMode::Evacuate)
            .flat_map(|t| {
                t.regions
                    .iter()
                    .filter(|r| !r.was_draining)
                    .map(|r| r.region)
            })
            .collect()
    }

    /// Stop issuing work. Previously submitted reservations still settle by ticket.
    pub fn cancel_node_migration(&mut self, node_id: NodeId) -> bool {
        let Some(task) = self.tasks.get_mut(&node_id) else {
            return false;
        };
        if !task.progress.active {
            return false;
        }
        task.progress.cancelled = true;
        task.finish();
        true
    }

    /// The I/O fence and directory keep ownership after the executor retires.
    pub fn remove_node(&mut self, node_id: NodeId) {
        if let Some(task) = self.tasks.remove(&node_id) {
            for ticket in task.in_flight.keys() {
                self.ticket_to_node.remove(ticket);
            }
        }
    }

    pub fn progress(&self, node_id: NodeId) -> Option<KvMigrationProgress> {
        self.tasks.get(&node_id).map(NodeMigrationTask::progress)
    }

    pub fn is_completed_or_absent(&self, node_id: NodeId) -> bool {
        self.tasks
            .get(&node_id)
            .is_none_or(|t| !t.progress.active && t.in_flight.is_empty())
    }

    /// A completed scan can leave skipped or occupied descriptors. Check
    /// cordoned source regions incrementally before allowing their removal.
    pub(crate) fn verify_drain(
        &mut self,
        node_id: NodeId,
        cluster: &ClusterState,
        cache: &ClusterCache,
    ) -> bool {
        let Some(task) = self.tasks.get_mut(&node_id) else {
            return false;
        };
        if task.spec.mode != MigrationMode::Evacuate
            || task.progress.active
            || task.progress.cancelled
            || !task.in_flight.is_empty()
            || task.progress.moves_failed != 0
        {
            return false;
        }
        let mut budget = 2048;
        while let Some(r) = task.regions.get(task.verified_region) {
            let Some(meta) = cluster.region(r.region) else {
                return false;
            };
            let end = meta.slots.min(task.verified_slot.saturating_add(budget));
            if !meta.draining {
                return false;
            }
            if !cache.range_is_empty(r.region, task.verified_slot, end) {
                // A destination may have joined after the initial scan. A
                // pending drain owns the cordon and may retry the missed region.
                if r.missed_target
                    && r.destination(cluster, cache, &task.spec, self.policy.as_deref())
                        .is_some()
                {
                    let missed = &mut task.regions[task.verified_region];
                    missed.missed_target = false;
                    missed.cursor = task.verified_slot;
                    missed.pass_done = false;
                    task.progress.active = true;
                    task.progress.skipped_no_target -= 1;
                    task.wake = Some(Instant::now());
                }
                return false;
            }
            budget -= end - task.verified_slot;
            if end < meta.slots {
                task.verified_slot = end;
                return false;
            }
            task.verified_region += 1;
            task.verified_slot = 0;
        }
        true
    }

    pub fn active_node_ids(&self) -> Vec<NodeId> {
        let now = Instant::now();
        self.tasks
            .iter()
            .filter(|(_, t)| t.progress.active && t.wake.is_none_or(|at| at <= now))
            .map(|(&id, _)| id)
            .collect()
    }

    pub fn on_ticket_done(&mut self, ticket: TicketId, ok: bool) -> Option<NodeId> {
        let node_id = self.ticket_to_node.remove(&ticket)?;
        let task = self.tasks.get_mut(&node_id)?;
        let flight = task.in_flight.remove(&ticket)?;
        task.progress.in_flight_bytes -= flight.bytes;
        if ok {
            task.progress.moves_completed += flight.count;
            task.progress.bytes_completed =
                task.progress.bytes_completed.saturating_add(flight.bytes);
        } else {
            task.progress.moves_failed += flight.count;
        }
        if !task.progress.active && task.in_flight.is_empty() {
            task.finish();
        }
        Some(node_id)
    }

    /// Bound descriptor visits independently of the number of idle regions.
    pub fn step_node(
        &mut self,
        node_id: NodeId,
        node_has_active_requests: bool,
        cluster: &ClusterState,
        cache: &mut ClusterCache,
    ) -> MigrationStepOutput {
        let mut output = MigrationStepOutput::default();
        let Some(task) = self.tasks.get_mut(&node_id) else {
            return output;
        };
        let now = Instant::now();
        if !task.progress.active || task.wake.is_some_and(|at| now < at) {
            return output;
        }
        task.wake = None;
        task.progress.blocked_reason = None;
        task.saw_active_requests |= node_has_active_requests;
        let mut budget: u32 = 4096;
        let max_slots = task.spec.max_slots_per_batch;

        while task.in_flight.len() < task.spec.max_in_flight_batches {
            let Some(idx) = task.regions.iter().position(|r| !r.pass_done) else {
                if !task.in_flight.is_empty() {
                    break;
                }
                if task.spec.mode == MigrationMode::Evacuate && node_has_active_requests {
                    task.progress.blocked_reason = Some("ActiveRequests".into());
                    break;
                }
                if task.final_pass() {
                    continue;
                }
                if task.progress.skipped_no_target > 0 {
                    task.progress.blocked_reason = Some("NoReachableTarget".into());
                } else if task.progress.skipped_unsupported > 0 {
                    task.progress.blocked_reason = Some("UnsupportedComponent".into());
                } else if task.spec.mode == MigrationMode::Evacuate
                    && task
                        .regions
                        .iter()
                        .any(|r| r.occupied(cache, &task.spec) > 0)
                {
                    task.progress.blocked_reason = Some("SourceStillOccupied".into());
                }
                task.finish();
                break;
            };
            if budget == 0 {
                task.wake = Some(now);
                break;
            }
            let r = &task.regions[idx];
            if task.in_flight.values().any(|f| f.tier < r.tier) {
                break;
            }
            let Some(dst_pool) = r.destination(cluster, cache, &task.spec, self.policy.as_deref())
            else {
                budget -= 1;
                if !r.missed_target && r.occupied(cache, &task.spec) > 0 {
                    task.regions[idx].missed_target = true;
                    task.progress.skipped_no_target += 1;
                }
                task.regions[idx].pass_done = true;
                continue;
            };
            let options = task.options(r);
            let missed = r.missed_target;
            let kind = r.kind;
            let ev = match cache.evacuate_region(
                cluster,
                r.region,
                dst_pool,
                r.cursor,
                budget,
                max_slots,
                r.tier.is_persistent(),
                task.spec.target_node,
                task.spec.source_pool,
                options,
                None,
            ) {
                Ok(ev) => ev,
                Err(_) => {
                    task.progress.blocked_reason = Some("InvalidRegion".into());
                    task.progress.moves_failed += 1;
                    task.finish();
                    break;
                }
            };
            budget = budget.saturating_sub(ev.next_cursor.saturating_sub(r.cursor).max(1));
            if missed {
                task.progress.skipped_no_target -= 1;
                task.regions[idx].missed_target = false;
            }
            task.regions[idx].cursor = ev.next_cursor;
            task.regions[idx].pass_done = ev.done_pass;
            task.regions[idx].saw_pinned |= ev.skipped_pinned != 0 || ev.skipped_evacuating != 0;
            task.progress.dropped_dedup += u64::from(ev.dropped_dedup);
            task.progress.already_present += u64::from(ev.already_present);
            task.progress.skipped_pinned += u64::from(ev.skipped_pinned);
            task.progress.skipped_unsupported += u64::from(ev.skipped_unsupported);

            let mut bytes = 0;
            for batch in ev.batches {
                bytes += task.schedule(idx, &batch);
                self.ticket_to_node.insert(batch.ticket, node_id);
                output.batches.push(batch);
            }
            if bytes != 0
                && task.regions.iter().any(|r| !r.pass_done)
                && let Some(rate) = task.spec.bandwidth_bytes_per_sec
            {
                let nanos = (u128::from(bytes) * 1_000_000_000).div_ceil(u128::from(rate));
                task.wake =
                    now.checked_add(Duration::from_nanos(nanos.min(u128::from(u64::MAX)) as u64));
                break;
            }
            if ev.waiting_bytes.is_some() && bytes == 0 {
                if task.in_flight.is_empty() {
                    task.progress.blocked_reason = Some("ByteBudgetTooSmall".into());
                    task.progress.moves_failed += 1;
                    task.finish();
                }
                break;
            }
            if let Some(blocked_pool) = ev.blocked {
                task.progress.blocked_reason = Some("InsufficientTargetCapacity".into());
                // A shared pool may contain the only source, or unconstrained
                // regions on peers outside an explicit destination. Reclaim
                // there cannot guarantee progress and may evict the source.
                if cache
                    .region_occupancy(task.regions[idx].region, blocked_pool)
                    .is_none()
                    && task.spec.target_node.is_none()
                    && task.spec.mode != MigrationMode::Copy
                {
                    output.blocked_reclaim.push((
                        ReclaimPlan {
                            pool: blocked_pool,
                            kind: ev.blocked_kind.unwrap_or(kind),
                            target_free: if ev.blocked_bytes.is_some() {
                                1
                            } else {
                                max_slots
                            },
                            max_nodes: 64,
                        },
                        ev.blocked_bytes,
                    ));
                }
                break;
            }
        }
        output
    }
}

/// Terminal tasks remain queryable and keep the selected region inventory.
/// Verification and bandwidth cursors only have meaning during an evacuation.
#[derive(serde::Serialize, serde::Deserialize)]
pub(crate) struct CompletedMigration {
    spec: KvMigrationSpec,
    regions: Vec<RegionMigrationState>,
    progress: KvMigrationProgress,
}

impl KvMigrationManager {
    pub(crate) fn migration_preflight(&self) -> Result<(), String> {
        if self.policy.is_some() {
            return Err("cache migration policy has no handoff binding".into());
        }
        if !self.ticket_to_node.is_empty()
            || self
                .tasks
                .values()
                .any(|t| t.progress.active || !t.in_flight.is_empty() || t.wake.is_some())
        {
            return Err("explicit KV migration or completion pending".into());
        }
        Ok(())
    }

    pub(crate) fn completed_image(&self) -> BTreeMap<NodeId, CompletedMigration> {
        self.tasks
            .iter()
            .map(|(&id, task)| {
                (
                    id,
                    CompletedMigration {
                        spec: task.spec.clone(),
                        regions: task.regions.clone(),
                        progress: task.progress(),
                    },
                )
            })
            .collect()
    }

    pub(crate) fn from_completed(
        tasks: BTreeMap<NodeId, CompletedMigration>,
        now: Instant,
    ) -> Result<Self, String> {
        let mut manager = Self::new();
        for (id, task) in tasks {
            let p = &task.progress;
            if p.active
                || p.in_flight_batches != 0
                || p.in_flight_bytes != 0
                || p.mode != task.spec.mode
                || p.regions_total as usize != task.regions.len()
                || p.regions_done as usize != task.regions.iter().filter(|r| r.pass_done).count()
            {
                return Err("invalid completed KV migration".into());
            }
            manager.tasks.insert(
                id,
                NodeMigrationTask {
                    spec: task.spec,
                    regions: task.regions,
                    progress: task.progress,
                    started: now,
                    wake: None,
                    verified_region: 0,
                    verified_slot: 0,
                    final_pass_started: false,
                    saw_active_requests: false,
                    in_flight: HashMap::new(),
                },
            );
        }
        Ok(manager)
    }
}
