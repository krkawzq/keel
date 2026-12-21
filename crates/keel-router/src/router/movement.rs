//! Only this owner can change execution epochs. Every inactive target has
//! a real directory lease, independent of the incumbent and the checkpoint.
use super::*;
use crate::queue::{Continuations, ResumeRef};
use crate::wire::{
    ActivateMoveReq, FreezeMoveDone, FreezeMoveReq, ImportMoveReq, MoveCommand, MoveKey,
    MovePayload, MoveReceipt, WriterGrant,
};
use keel_engine_protocol::CutPhase;

/// Keep scans proportional to live allocations. Allocations hold stable
/// slots while the dense request list can move its last row into a hole.
pub(super) struct Incumbents {
    ids: Vec<(ReqId, u32)>,
    positions: Vec<u32>,
    free: Vec<u32>,
}

impl Incumbents {
    pub(super) fn new(max: u32) -> Self {
        let max = max.min(65_536) as usize;
        Self {
            ids: Vec::with_capacity(max),
            positions: Vec::with_capacity(max),
            free: Vec::new(),
        }
    }

    pub(super) fn acquire(&mut self, req: ReqId) -> u32 {
        let pos = u32::try_from(self.ids.len()).expect("lease position");
        let slot = if let Some(slot) = self.free.pop() {
            self.positions[slot as usize] = pos;
            slot
        } else {
            self.positions.push(pos);
            pos
        };
        self.ids.push((req, slot));
        slot
    }

    pub(super) fn release(&mut self, slot: u32) {
        let pos = self.positions[slot as usize];
        let (_, removed) = self.ids.swap_remove(pos as usize);
        debug_assert_eq!(slot, removed);
        if let Some(&(_, moved)) = self.ids.get(pos as usize) {
            self.positions[moved as usize] = pos;
        }
        self.free.push(slot);
    }

    pub(super) fn requests(&self) -> impl Iterator<Item = ReqId> + '_ {
        self.ids.iter().map(|&(req, _)| req)
    }

    pub(super) fn len(&self) -> usize {
        self.ids.len()
    }
}

const PREFLIGHT_RETRY: Duration = Duration::from_millis(50);

/// A local preflight can be blocked by a short-lived owner. Keep the
/// retry with the role operation so removal also removes its wakeup.
#[derive(Clone, Copy)]
pub(super) struct DeferredEvacuation {
    pub(super) retry_at: Instant,
    backoff: Duration,
    limits: crate::resource::MoveLimits,
    replica_epoch: u64,
    cursor: usize,
    release_cursor: usize,
}

#[derive(Default)]
pub(super) struct Movement {
    pub(super) index: HashMap<ReplicaId, Incumbents>,
    pub(super) owners: BTreeMap<ReqId, Moving>,
    ready: Continuations,
    sequence: u64,
    dispatch: u64,
    pub(super) parked: usize,
    reserved: u64,
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum Stage {
    Reserving,
    Freezing,
    Thawing,
    Parking,
    Queued,
    Importing,
    Committed,
    Aborting,
}

struct LocalGrants {
    pages: Vec<(KindId, Vec<SlotRef>)>,
    boundary: Vec<(KindId, SlotRef)>,
    private: Vec<(KindId, SlotRef)>,
}

impl From<crate::cache::AdmitResult> for LocalGrants {
    fn from(admit: crate::cache::AdmitResult) -> Self {
        Self {
            pages: admit.page_tables,
            boundary: admit.boundary_slots,
            private: admit.private_slots,
        }
    }
}

pub(super) struct Moving {
    source: MoveKey,
    plan: FreezeMoveReq,
    pub(super) ingress: IngressReturn,
    prompt: bool,
    work: Option<crate::cluster::PrefillWork>,
    tier: TierId,
    pages: u32,
    reservation: u64,
    start: Instant,
    phase_start: Instant,
    pause_end: Instant,
    resume: ResumeRef,
    stage: Stage,
    direct: bool,
    can_park: bool,
    media: Vec<crate::MediaBlobRef>,
    checkpoint: Option<FreezeMoveDone>,
    job: Option<(Box<PreprocessedJob>, PromptUsage)>,
    target: Option<(MoveKey, Allocation, LocalGrants)>,
    committed: Option<MoveKey>,
    reader_hold: Option<Allocation>,
    excluded: HashSet<ReplicaId>,
    retry_at: Option<Instant>,
    cancelled: bool,
}

impl Movement {
    pub(super) fn importing_prefills(
        &self,
    ) -> impl Iterator<Item = crate::resource::RemotePrefill<'_>> {
        self.owners.values().filter_map(|m| {
            // Direct transfers retain their active source until commit.
            if m.stage != Stage::Importing || m.direct || m.cancelled || !m.prompt {
                return None;
            }
            let target = m.target.as_ref()?.0;
            let job = m.job.as_ref()?.0.as_ref();
            let cut = &m.checkpoint.as_ref()?.cut;
            Some(crate::resource::RemotePrefill {
                producer: target.replica,
                lease: target.lease,
                job,
                bound: false,
                importing_remaining: Some(
                    cut.prompt_len
                        .saturating_sub(cut.kv_cursor)
                        .min(u64::from(u32::MAX)) as u32,
                ),
            })
        })
    }

    pub(super) fn queued(
        &self,
    ) -> impl Iterator<Item = (ReplicaId, &TierId, Option<(u32, u32)>, Instant)> {
        self.owners.values().filter_map(|m| {
            if m.stage != Stage::Queued || m.cancelled || m.target.is_some() {
                return None;
            }
            let cut = &m.checkpoint.as_ref()?.cut;
            let prompt = m.prompt.then_some((
                cut.prompt_len as u32,
                cut.prompt_len.saturating_sub(cut.kv_cursor) as u32,
            ));
            Some((m.source.replica, &m.tier, prompt, m.start))
        })
    }

    pub(super) fn deadline(&self) -> Option<Instant> {
        self.owners
            .values()
            .filter(|m| !m.cancelled || m.retry_at.is_some())
            .map(|m| {
                if m.cancelled {
                    m.retry_at.unwrap()
                } else if m.stage == Stage::Freezing {
                    m.pause_end - (m.pause_end - m.start).min(Duration::from_millis(200)) / 2
                } else if matches!(m.stage, Stage::Queued | Stage::Committed | Stage::Aborting) {
                    m.retry_at.unwrap_or(m.pause_end).min(m.pause_end)
                } else {
                    m.pause_end
                }
            })
            .min()
    }

    pub(super) fn counts(&self, rid: ReplicaId) -> (usize, usize, usize) {
        self.owners
            .values()
            .filter(|m| m.source.replica == rid)
            .fold((0, 0, 0), |(n, p, i), m| {
                (
                    n + 1,
                    p + usize::from(!m.direct && m.checkpoint.is_some() && m.committed.is_none()),
                    i + usize::from(m.stage == Stage::Importing),
                )
            })
    }

    pub(super) fn node_dependencies(&self) -> impl Iterator<Item = (ReqId, NodeId)> + '_ {
        self.owners.values().flat_map(|m| {
            let source = m.committed.is_none().then_some(m.source.node);
            let target = m
                .target
                .as_ref()
                .map(|t| t.0.node)
                .filter(|n| Some(*n) != source);
            source
                .into_iter()
                .chain(target)
                .map(|node| (m.source.req, node))
        })
    }

    pub(super) fn touching(&self, node: NodeId) -> impl Iterator<Item = ReqId> + '_ {
        self.node_dependencies()
            .filter_map(move |(id, n)| (n == node).then_some(id))
    }

    pub(super) fn readers(&self, node: NodeId) -> Vec<MoveKey> {
        self.owners
            .values()
            .filter_map(|m| {
                let key = m.target.as_ref()?.0;
                (key.node == node && matches!(m.stage, Stage::Importing | Stage::Aborting))
                    .then_some(key)
            })
            .collect()
    }

    pub(super) fn target_replicas(&self) -> impl Iterator<Item = ReplicaId> + '_ {
        self.owners.values().flat_map(|m| {
            m.target
                .as_ref()
                .map(|t| t.0.replica)
                .into_iter()
                .chain(m.reader_hold.as_ref().map(|a| a.replica))
        })
    }

    pub(super) fn targets(&self, rid: ReplicaId) -> bool {
        // A committed seat is already charged through the active request.
        // Keep its role generation stable until the activation receipt, but
        // do not count it twice in the policy's role holds.
        self.target_replicas().any(|id| id == rid)
            || self
                .owners
                .values()
                .any(|m| m.committed.is_some_and(|key| key.replica == rid))
    }

    fn account(&self) {
        obs::gauge("elastic_parked_requests", self.parked as f64);
        obs::gauge("elastic_reserved_bytes", self.reserved as f64);
    }
}

fn same_layout(
    a: &[keel_engine_protocol::KvKindSpec],
    b: &[keel_engine_protocol::KvKindSpec],
) -> bool {
    // Device ordinals and NUMA placements are local. Every rank must
    // agree on the bytes copied for each logical slot.
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            a.id == b.id
                && a.coverage == b.coverage
                && a.schema == b.schema
                && a.ranks.len() == b.ranks.len()
                && a.ranks.iter().zip(&b.ranks).all(|(x, y)| {
                    x.rank == y.rank
                        && x.slot_bytes == y.slot_bytes
                        && x.parts == y.parts
                        && x.part_ids == y.part_ids
                        && x.layout == y.layout
                        && x.packing == y.packing
                        && x.dtype == y.dtype
                })
        })
}

fn page_footprint(kinds: &[keel_engine_protocol::KvKindSpec], world: u32) -> Option<u64> {
    let mut bytes = 0u64;
    for kind in kinds {
        if world == 0
            || kind.ranks.is_empty()
            || kind.ranks.len() > world as usize
            || (kind.coverage == Coverage::EveryPage && kind.ranks.len() != world as usize)
        {
            return None;
        }
        for (rank, spec) in kind.ranks.iter().enumerate() {
            if spec.rank as usize != rank {
                return None;
            }
            if kind.coverage == Coverage::EveryPage {
                if kind.schema.storage != keel_engine_protocol::CacheStorage::Fixed
                    || kind.schema.rank_groups.len() > 1
                {
                    return None;
                }
                bytes = bytes.checked_add(spec.slot_bytes)?;
            }
        }
    }
    (bytes != 0).then_some(bytes)
}

impl<P: RouterPolicy> Router<P> {
    pub fn parked_requests(&self) -> usize {
        self.movement.parked
    }

    pub fn moving_requests(&self) -> usize {
        self.movement.owners.len()
    }

    fn send_move(&mut self, cmd: MoveCommand) {
        self.actions.push(RouterAction::Elastic(Box::new(cmd)));
    }

    pub(super) fn valid_writer(&self, k: MoveKey) -> bool {
        self.movement
            .owners
            .get(&k.req)
            .is_some_and(|m| !m.cancelled && m.committed == Some(k))
    }

    pub(super) fn freezing_writer(&self, key: MoveKey) -> Option<(&IngressReturn, Addr)> {
        let m = self.movement.owners.get(&key.req)?;
        if m.source != key
            || m.prompt
            || m.cancelled
            || !matches!(m.stage, Stage::Freezing | Stage::Thawing)
        {
            return None;
        }
        let node = self.cluster.node(key.node)?;
        if node.incarnation != key.incarnation || !node.healthy {
            return None;
        }
        Some((&m.ingress, node.control_addr?))
    }

    pub(super) fn valid_move_command(&self, cmd: &MoveCommand) -> bool {
        let k = cmd.key();
        if !self
            .cluster
            .node(k.node)
            .is_some_and(|n| n.incarnation == k.incarnation)
        {
            return false;
        }
        // Retire addresses immutable storage by full key and may trail a newer move.
        if matches!(cmd, MoveCommand::Retire(_)) {
            return true;
        }
        let Some(m) = self.movement.owners.get(&k.req) else {
            return false;
        };
        match cmd {
            MoveCommand::Reserve(_) => m.source == k && m.stage == Stage::Reserving,
            MoveCommand::Park(_) => m.source == k && m.stage == Stage::Parking,
            MoveCommand::Freeze(_) => m.source == k && m.stage == Stage::Freezing,
            MoveCommand::Import(_) => {
                m.stage == Stage::Importing && m.target.as_ref().is_some_and(|t| t.0 == k)
            }
            MoveCommand::Activate(_) => self.valid_writer(k),
            MoveCommand::Abort(_) => {
                m.stage == Stage::Aborting && m.target.as_ref().is_some_and(|t| t.0 == k)
            }
            MoveCommand::Thaw(_) => m.source == k && m.stage == Stage::Thawing,
            MoveCommand::Retire(_) => true,
        }
    }

    fn transfer_peer(&self, src: &ReplicaState, r: &ReplicaState, direct: bool) -> bool {
        r.node_id != src.node_id
            && r.healthy
            && !r.is_draining()
            && r.is_transfer_available()
            && r.capabilities.has_feature(crate::wire::ELASTIC_MOVE_V2)
            && r.domain == src.domain
            && same_layout(&r.capabilities.kv_kinds, &src.capabilities.kv_kinds)
            && (!direct
                || src.domain.kinds_with(Coverage::EveryPage).all(|kind| {
                    let i = kind.0 as usize;
                    src.workspace_regions
                        .get(i)
                        .zip(r.workspace_regions.get(i))
                        .is_some_and(|(&a, &b)| self.cluster.can_transfer(a, b))
                }))
            && self.registration(r.id).is_some_and(|dest| {
                dest.generation.exact_resume
                    && self.registration(src.id).is_some_and(|s| {
                        s.identity == dest.identity && s.generation == dest.generation
                    })
            })
            && self.cluster.node(r.node_id).is_some_and(|n| {
                n.healthy && n.lifecycle == NodeLifecycle::Active && n.control_addr.is_some()
            })
    }

    pub(super) fn can_redirect_producer(&self, id: ReplicaId, p: &Prefill) -> bool {
        let Some(pages) = self.cache.lease_capacity(p.p.lease) else {
            return false;
        };
        let job = &p.job;
        self.cluster.replica(id).is_some_and(|src| {
            src.role == ReplicaRole::Prefill
                && src.capabilities.has_feature(crate::wire::ELASTIC_MOVE_V2)
                && self.registration(id).is_some_and(|s| {
                    s.generation.exact_resume
                        && page_footprint(&src.capabilities.kv_kinds, s.identity.world_size)
                            .is_some()
                })
                && self.cluster.prefill_replicas().any(|rep| {
                    rep.role == ReplicaRole::Prefill
                        && pages <= self.workspace_capacity(rep)
                        && self.prefill_candidate(job, rep)
                        && self.transfer_peer(src, rep, true)
                })
        })
    }

    fn routes(&self, m: &Moving, open: bool) -> Vec<ReplicaId> {
        let Some(src) = self.cluster.replica(m.source.replica) else {
            return vec![];
        };
        let role = if m.prompt {
            ReplicaRole::Prefill
        } else {
            ReplicaRole::Decode
        };
        let producer = m.job.as_ref().map(|(job, _)| job.as_ref()).or_else(|| {
            self.active
                .get(&m.source.req)
                .and_then(RequestState::unbound_prefill)
        });
        let cursor = m.checkpoint.as_ref().map_or(0, |c| c.cut.kv_cursor);
        let needs_vision = producer.is_some_and(|job| {
            job.media_spans
                .iter()
                .any(|span| u64::from(span.end_token) > cursor)
        });
        let mut peers: Vec<_> = self
            .cluster
            .all_replicas()
            .filter(|r| {
                r.role == role
                    && (!needs_vision
                        || r.capabilities
                            .has_feature(keel_engine_protocol::VISION_BATCH_V1))
                    && producer.is_none_or(|job| self.eligible(job, r) && self.prompt_fits(r, job))
                    && !m.excluded.contains(&r.id)
                    && (m.prompt || r.tier.as_ref() == Some(&m.tier))
                    && self.transfer_peer(src, r, m.direct)
                    && m.pages <= self.workspace_capacity(r)
                    && (!open
                        || if m.prompt {
                            self.can_admit_prefill(r, m.pages)
                        } else {
                            self.can_admit_decode(r)
                        })
            })
            .map(|r| (r.effective_seqs(), r.id))
            .collect();
        peers.sort_unstable();
        peers.into_iter().map(|(_, id)| id).collect()
    }

    fn reserve_import(&mut self, m: &mut Moving) -> bool {
        let routes = self.routes(m, true);
        self.reserve_import_on(m, routes)
    }

    fn reserve_import_on(&mut self, m: &mut Moving, routes: Vec<ReplicaId>) -> bool {
        let mut shortages = Vec::new();
        let vision = if m.prompt {
            let job = m.job.as_ref().map(|(job, _)| job.as_ref()).or_else(|| {
                self.active
                    .get(&m.source.req)
                    .and_then(RequestState::unbound_prefill)
            });
            job.and_then(|job| {
                let cursor = m.checkpoint.as_ref().map_or(0, |c| c.cut.kv_cursor);
                let spans: Vec<_> = job
                    .media_spans
                    .iter()
                    .filter(|span| u64::from(span.end_token) > cursor)
                    .cloned()
                    .collect();
                crate::vision::VisionDemand::new(m.source.req, &spans)
            })
        } else {
            None
        };
        for rid in routes {
            let Some(r) = self.cluster.replica(rid) else {
                continue;
            };
            if vision.is_some()
                && !r
                    .capabilities
                    .has_feature(keel_engine_protocol::VISION_BATCH_V1)
            {
                continue;
            }
            let node = r.node_id;
            let Some(owner) = self.cluster.node(node) else {
                continue;
            };
            // A cut restores model-private state directly. A resumed prompt
            // needs a fresh slot to save the eventual P-to-D handoff.
            let handoff = if m.prompt {
                r.domain
                    .kinds_with(Coverage::Handoff)
                    .map(|kind| (kind, 1))
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            let admit = match self.cache.admit(
                &self.cluster,
                &AdmitParams {
                    domain: &r.domain,
                    workspace: r.workspace_pool,
                    dst_node: node,
                    keys: &[],
                    max_use_pages: 0,
                    need_boundary: &[],
                    total_pages: m.pages,
                    private_slots: &handoff,
                    snapshots: None,
                    accounted_pages: m.pages,
                },
                |_, _| None,
            ) {
                Ok(admit) => admit,
                Err(ClusterCacheError::Exhausted {
                    pool,
                    kind,
                    requested,
                    ..
                }) => {
                    shortages.push(ReclaimPlan {
                        pool,
                        kind,
                        target_free: requested,
                        max_nodes: 64,
                    });
                    continue;
                }
                Err(_) => continue,
            };
            let k = MoveKey {
                node,
                replica: rid,
                lease: admit.lease,
                incarnation: owner.incarnation,
                replica_epoch: r.replica_epoch,
                generation: r.role_generation,
                owner_epoch: m.source.owner_epoch + if m.direct { 1 } else { 2 },
                ..m.source
            };
            let charge = if m.prompt {
                Charge::Prefill
            } else {
                Charge::Reserved(u64::from(m.pages) * u64::from(r.capabilities.page_tokens))
            };
            let mut a = Allocation::acquire(self, k.req, m.tier.clone(), node, rid, &admit, charge);
            if let Some(demand) = &vision {
                if !self
                    .vision_budget
                    .reserve(self.cluster.replica(rid).unwrap(), demand)
                {
                    a.release(self, false);
                    continue;
                }
                self.vision_budget.prepared(rid);
                a.vision = true;
            }
            if m.prompt {
                a.charge_prefill(self, m.pages, m.work.and_then(|w| w.group).map(|g| g.id));
            }
            m.target = Some((k, a, admit.into()));
            return true;
        }
        // A parked import can exceed the maintenance watermark. Ask for
        // its actual footprint only when no peer could take it immediately.
        for plan in shortages {
            self.request_reclaim(plan);
        }
        false
    }

    /// Each lease can reach a stable cut independently of its neighbours.
    pub(super) fn start_evacuation(&mut self, rid: ReplicaId, limits: crate::resource::MoveLimits) {
        if limits.pause.is_zero()
            || limits.pause > Duration::from_secs(30)
            || limits.requests == 0
            || limits.bytes == 0
        {
            return;
        }
        let Some(rep) = self.cluster.replica(rid) else {
            return;
        };
        let Some(change) = self.role_changes.get_mut(&rid) else {
            return;
        };
        let now = Instant::now();
        change.evacuation = Some(DeferredEvacuation {
            retry_at: now,
            backoff: PREFLIGHT_RETRY,
            limits,
            replica_epoch: rep.replica_epoch,
            cursor: 0,
            release_cursor: 0,
        });
        self.retry_evacuation(rid, now);
    }

    /// Ownership changes can make a cut possible between timed sweeps.
    /// Coalesce wakeups on the pending role instead of starting another
    /// planning slice in each receipt handler.
    pub(super) fn wake_evacuation(&mut self, id: ReqId) {
        if self.role_changes.is_empty() || self.retiring.contains_key(&id) {
            return;
        }
        let replica = match self.active.get(&id) {
            Some(RequestState::Prefill(p)) if p.binding.is_none() => p.p.replica,
            Some(RequestState::Generation(g)) if g.source.is_none() => g.d.replica,
            _ => return,
        };
        if let Some(op) = self.role_changes.get_mut(&replica)
            && let Some(next) = &mut op.evacuation
        {
            next.retry_at = Instant::now();
            next.backoff = PREFLIGHT_RETRY;
        }
    }

    pub(super) fn retry_evacuation(&mut self, rid: ReplicaId, now: Instant) {
        let Some(op) = self.role_changes.get_mut(&rid) else {
            return;
        };
        let Some(job) = op.evacuation.filter(|job| job.retry_at <= now) else {
            return;
        };
        op.evacuation = None;
        let Some(rep) = self.cluster.replica(rid) else {
            return;
        };
        let Some(n) = self.cluster.node(rep.node_id) else {
            return;
        };
        if op.command.restart
            || !rep.is_transfer_available()
            || rep.replica_epoch != job.replica_epoch
            || rep.pending_role != Some(op.command.role)
            || rep.role_generation.checked_add(1) != Some(op.command.generation)
            || !n.healthy
            || n.incarnation != op.command.incarnation
            || n.lifecycle != NodeLifecycle::Active
        {
            return;
        }
        let Some(reg) = self.fleet.receipt(rid).filter(|s| {
            s.generation.exact_resume && rep.capabilities.has_feature(crate::wire::ELASTIC_MOVE_V2)
        }) else {
            obs::count("elastic_no_exact_resume_total", 1);
            return;
        };
        let world = reg.identity.world_size;
        let kinds = &rep.capabilities.kv_kinds;
        let Some(per_page) = page_footprint(kinds, world) else {
            obs::count("elastic_unsupported_layout_total", 1);
            return;
        };
        let Some(index) = self.movement.index.get(&rid) else {
            return;
        };
        if index.ids.is_empty() {
            return;
        }
        let limits = job.limits;
        // Scan at most one slice per poll. Rotation also gives a later
        // incumbent first access to credits returned by an early rejection.
        const SCAN: usize = 256;
        const BURST: usize = 8;
        let extent = index.ids.len();
        let start = job.cursor % extent;
        let mut through = start;
        let mut plans = Vec::new();
        let mut sequence = self.movement.sequence;
        let mut remaining = limits.bytes.saturating_sub(self.movement.reserved);
        let large = world > 1 || kinds.iter().any(|k| k.coverage != Coverage::EveryPage);
        let free = (limits.requests as usize).saturating_sub(self.movement.owners.len());
        for i in start..(start + SCAN).min(extent) {
            if plans.len() == free.min(BURST) || sequence == u64::MAX {
                break;
            }
            through = i + 1;
            let (id, _) = index.ids[i];
            if self.movement.owners.contains_key(&id)
                || self.retiring.contains_key(&id)
                || self.prefill_queue.waits.contains(id)
            {
                continue;
            }
            let Some(s) = self.active.get(&id) else {
                continue;
            };
            let (a, prompt, media) = match s {
                RequestState::Prefill(p)
                    if p.binding.is_none() && rep.role == ReplicaRole::Prefill =>
                {
                    (&p.p, true, !p.job.media_spans.is_empty())
                }
                RequestState::Generation(g)
                    if g.source.is_none()
                        && g.pending_finish.is_none()
                        && g.pending_job.is_none()
                        && g.frontier_writes.is_empty()
                        && rep.role == ReplicaRole::Decode =>
                {
                    (&g.d, false, !g.media.is_empty())
                }
                _ => continue,
            };
            if a.replica != rid || a.load.is_some() {
                continue;
            }
            let Some(pages) = self.cache.lease_capacity(a.lease) else {
                continue;
            };
            let Some((arrival, deadline, spent, epoch, previous)) = self.accounting.move_clock(id)
            else {
                continue;
            };
            // This deadline belongs to the completed admission queue.
            // Preserve its priority without expiring a long active generation.
            let end = now + limits.pause;
            if epoch > u64::MAX - 2 {
                continue;
            }
            let metadata = if large || media {
                MovePayload::MAX_BYTES
            } else {
                MovePayload::LIMIT
            };
            let reservation = metadata.min(limits.bytes);
            // Generation reserves an entire sealed output envelope before
            // publishing the cut. Prompt cuts have no writer.
            if !prompt && reservation <= 32 << 20 {
                obs::count("elastic_budget_wait_total", 1);
                continue;
            }
            if reservation > remaining {
                obs::count("elastic_budget_wait_total", 1);
                // Preserve the next owner's position across a byte-limited slice.
                through = i;
                break;
            }
            remaining -= reservation;
            sequence += 1;
            let source = MoveKey {
                req: id,
                sequence,
                owner_epoch: epoch,
                replica: rid,
                lease: a.lease,
                replica_epoch: rep.replica_epoch,
                generation: rep.role_generation,
                node: rep.node_id,
                incarnation: n.incarnation,
            };
            let m = Moving {
                source,
                work: rep.prefill_work.get(&a.lease).copied(),
                ingress: s.ingress().unwrap().clone(),
                tier: a.tier.clone(),
                plan: FreezeMoveReq {
                    key: source,
                    prompt,
                    direct: false,
                    // A role change must also evacuate a stalled owner.
                    // The committed cut may repeat, but cannot regress.
                    min_cursor: previous.unwrap_or(0),
                    reservation,
                    max_requests: limits.requests,
                    max_bytes: limits.bytes,
                },
                prompt,
                pages,
                start: now,
                phase_start: now,
                pause_end: end,
                reservation,
                stage: Stage::Reserving,
                direct: true,
                can_park: false,
                media: Vec::new(),
                checkpoint: None,
                job: None,
                committed: None,
                reader_hold: None,
                target: None,
                cancelled: false,
                excluded: HashSet::new(),
                retry_at: None,
                resume: ResumeRef {
                    unbounded: deadline.is_none(),
                    deadline: deadline.unwrap_or(arrival),
                    arrival,
                    req: id,
                    owner_epoch: epoch + 1,
                    move_id: sequence,
                },
            };
            plans.push((m, spent));
        }
        let advance = through < extent && through != start;
        let mut next = DeferredEvacuation {
            retry_at: now + job.backoff,
            backoff: (job.backoff * 2).min(Duration::from_secs(1)),
            cursor: through % extent,
            ..job
        };
        // Revisit early bindings independently of reservation credits. A
        // producer route may appear while all credits are still occupied.
        let mut release = Vec::new();
        if rep.role == ReplicaRole::Prefill && !self.bound_decode_leases.is_empty() {
            let offset = job.release_cursor.min(extent);
            let mut end = offset;
            for i in offset..(offset + SCAN).min(extent) {
                end = i + 1;
                let (id, _) = index.ids[i];
                if matches!(self.active.get(&id), Some(RequestState::Prefill(p))
                        if p.p.replica == rid && p.can_release_for_role())
                {
                    release.push(id);
                    if release.len() == BURST {
                        break;
                    }
                }
            }
            // A completed release sweep waits for the movement scan to
            // finish instead of continuously wrapping at a different speed.
            next.release_cursor = if end == extent && !advance { 0 } else { end };
        } else {
            next.release_cursor = 0;
        }
        for id in release {
            self.release_decode_target(rid, id);
        }
        self.movement.sequence = sequence;
        let mut admitted = 0;
        plans.sort_by_key(|(m, _)| m.resume);
        for (mut m, spent) in plans {
            let routes = self.routes(&m, false);
            if routes.is_empty() {
                obs::count("elastic_route_wait_total", 1);
                continue;
            }
            let open = routes
                .into_iter()
                .filter(|&id| {
                    let r = self.cluster.replica(id).unwrap();
                    if m.prompt {
                        self.can_admit_prefill(r, m.pages)
                    } else {
                        self.can_admit_decode(r)
                    }
                })
                .collect();
            // Full host fallback is optional. A direct transfer can carry
            // arbitrary KV through the retained source lease.
            let full = per_page
                .checked_mul(u64::from(m.pages))
                .and_then(|bytes| bytes.checked_add(m.reservation));
            if let Some(total) = full.filter(|&n| n - m.reservation <= remaining) {
                remaining -= total - m.reservation;
                m.can_park = true;
                m.reservation = total;
            }
            if !self.reserve_import_on(&mut m, open) {
                if !m.can_park {
                    continue;
                }
                m.direct = false;
            }
            let id = m.source.req;
            self.movement
                .ready
                .waits
                .enter(id, now, spent, Some(spent + (m.pause_end - now)));
            self.movement.reserved += m.reservation;
            m.plan.reservation = m.reservation;
            m.plan.direct = m.direct;
            self.send_move(MoveCommand::Reserve(m.plan.clone()));
            self.movement.owners.insert(id, m);
            admitted += 1;
            obs::count("elastic_reservations_total", 1);
        }
        if advance || next.release_cursor != 0 {
            next.retry_at = now + Duration::from_millis(1);
            next.backoff = job.backoff;
        } else if admitted > 0 {
            next.retry_at = now + PREFLIGHT_RETRY;
            next.backoff = PREFLIGHT_RETRY;
        }
        self.role_changes.get_mut(&rid).unwrap().evacuation = Some(next);
        self.movement.account();
    }

    fn retire_source(&mut self, m: &mut Moving) {
        let id = m.source.req;
        let mut a = match self.active.remove(&id).expect("frozen incumbent") {
            RequestState::Prefill(p) => {
                m.job = Some((p.job, p.usage));
                p.p
            }
            RequestState::Generation(g) => {
                m.media = g.media;
                g.d
            }
            RequestState::Cancelling(_) => unreachable!(),
        };
        a.cancel(self, id);
        self.retiring.insert(id, a);
    }

    fn queue_resume(&mut self, m: &mut Moving) {
        m.stage = Stage::Queued;
        self.movement.ready.push(m.prompt, m.tier.clone(), m.resume);
    }

    fn begin_import(&mut self, m: &mut Moving) -> bool {
        let Some((key, _, tables)) = m.target.as_ref() else {
            return false;
        };
        let Some(source) = self
            .cluster
            .node(m.source.node)
            .filter(|n| n.incarnation == m.source.incarnation)
        else {
            return false;
        };
        let Some(checkpoint) = m.checkpoint.clone() else {
            return false;
        };
        let peer = source.transport_peer_addr.clone();
        m.stage = Stage::Importing;
        m.phase_start = Instant::now();
        self.movement.dispatch = self.movement.dispatch.saturating_add(1);
        self.send_move(MoveCommand::Import(ImportMoveReq {
            key: *key,
            dispatch: self.movement.dispatch,
            checkpoint,
            peer,
            ingress: m.ingress.clone(),
            page_tables: tables.pages.clone(),
            boundary_slots: tables.boundary.clone(),
            private_slots: tables.private.clone(),
        }));
        true
    }

    pub(super) fn drive_resumes(&mut self, prompt: bool) {
        if self.movement.owners.is_empty() {
            return;
        }
        let pending: Vec<_> = self.movement.ready.candidates(prompt).collect();
        for work in pending {
            let id = work.id();
            let Some(mut m) = self.movement.owners.remove(&id) else {
                continue;
            };
            let now = Instant::now();
            if m.retry_at.is_some_and(|t| t <= now) {
                m.excluded.clear();
                m.retry_at = None;
            }
            if m.pause_end > now && self.reserve_import(&mut m) {
                m.retry_at = None;
                self.movement.ready.remove(prompt, &m.tier, m.resume);
                if !self.begin_import(&mut m) {
                    self.fail_move(m);
                    continue;
                }
            }
            self.movement.owners.insert(id, m);
        }
    }

    fn commit_import(&mut self, m: &mut Moving) {
        let (key, mut a, _) = m.target.take().unwrap();
        let id = key.req;
        if m.direct {
            self.retire_source(m);
        } else {
            self.movement.parked -= 1;
        }
        let checkpoint = m.checkpoint.as_ref().unwrap();
        let spent = self.movement.ready.waits.leave(id).unwrap_or_default();
        self.accounting
            .moved(id, key.owner_epoch, checkpoint.cut.kv_cursor, spent);
        let state = if let Some((job, usage)) = m.job.take() {
            let prompt = checkpoint.cut.prompt_len;
            let cursor = checkpoint.cut.kv_cursor;
            if let Some(mut work) = m.work {
                work.remaining = prompt.saturating_sub(cursor) as u32;
                work.submitted = 0;
                work.loading = false;
                work.gather_pages = 0;
                self.cluster
                    .replica_mut(key.replica)
                    .unwrap()
                    .prefill_work
                    .insert(key.lease, work);
            }
            self.policy.on_prefill_resumed(
                key.replica,
                key.lease,
                prompt,
                cursor,
                checkpoint.directive,
            );
            RequestState::Prefill(Prefill {
                queue_wait: spent,
                job,
                p: a,
                matched: 0,
                gather_clamped: false,
                usage,
                binding: None,
                pending_lead: None,
                release_requested: false,
            })
        } else {
            a.activate(self);
            let n = self.cluster.node(key.node).unwrap();
            let grant = WriterGrant {
                key,
                proc_name: n.proc_name.clone(),
                ep: n.control_addr.unwrap().ep.0,
                accepted_seq: checkpoint.sealed_seq.unwrap(),
            };
            self.actions.push(RouterAction::GrantWriter {
                ingress: m.ingress.clone(),
                grant,
            });
            RequestState::Generation(Generation {
                d: a,
                ingress: m.ingress.clone(),
                media: std::mem::take(&mut m.media),
                source: None,
                push_activated: true,
                pending_job: None,
                pending_finish: None,
                frontier_writes: Vec::new(),
            })
        };
        self.active.insert(id, state);
        m.committed = Some(key);
        obs::observe(
            "elastic_install_seconds",
            m.phase_start.elapsed().as_secs_f64(),
        );
        m.phase_start = Instant::now();
        m.stage = Stage::Committed;
        m.retry_at = Some(Instant::now() + Duration::from_millis(250));
        self.send_move(MoveCommand::Activate(ActivateMoveReq {
            key,
            digest: checkpoint.digest,
        }));
        obs::count("elastic_committed_total", 1);
    }

    fn discard_move(&mut self, mut m: Moving) {
        self.movement.ready.remove(m.prompt, &m.tier, m.resume);
        self.movement.ready.waits.leave(m.source.req);
        if let Some((_, a, _)) = m.target.take() {
            a.release(self, false);
        }
        if let Some(a) = m.reader_hold.take() {
            a.release(self, false);
        }
        if !m.direct && m.checkpoint.is_some() && m.committed.is_none() {
            self.movement.parked -= 1;
        }
        if let Some((job, _)) = &m.job {
            self.emit_drop_media(m.source.req, &job.media_blobs);
        }
        self.emit_drop_media(m.source.req, &m.media);
        self.movement.reserved -= m.reservation;
        // Make returned credits visible to the next slice without waiting
        // for the backoff timer. Rejections keep the normal retry cadence.
        if m.committed.is_some()
            && let Some(op) = self.role_changes.get_mut(&m.source.replica)
            && let Some(next) = &mut op.evacuation
        {
            next.retry_at = Instant::now();
            next.backoff = PREFLIGHT_RETRY;
        }
        self.send_move(MoveCommand::Retire(m.source));
        self.movement.account();
    }

    pub(super) fn terminal_move(&mut self, id: ReqId, lease: LeaseId) {
        if self.movement.owners.get(&id).is_some_and(|m| {
            m.source.lease == lease
                && m.direct
                && matches!(m.stage, Stage::Importing | Stage::Aborting)
        }) {
            self.fail_moving_owners(false, |key| key.req == id);
            return;
        }
        if self.movement.owners.get(&id).is_some_and(|m| {
            ((matches!(m.stage, Stage::Reserving | Stage::Freezing | Stage::Thawing)
                || (m.direct && m.stage == Stage::Queued))
                && m.source.lease == lease)
                || m.committed.is_some_and(|k| k.lease == lease)
        }) {
            let m = self.movement.owners.remove(&id).unwrap();
            self.discard_move(m);
        }
    }

    pub fn on_move_receipt(&mut self, done: MoveReceipt) {
        let key = done.key();
        let id = key.req;
        let Some(mut m) = self.movement.owners.remove(&id) else {
            return;
        };
        let source = m.source == key;
        let target = m.target.as_ref().is_some_and(|t| t.0 == key);
        let digest = m.checkpoint.as_ref().map(|c| c.digest);
        match done {
            MoveReceipt::Reserved(_) if source && m.stage == Stage::Reserving => {
                // Link can deliver the reservation before the timer pass.
                // No source mutation has happened yet. Release the grant
                // without issuing Freeze or cancelling the active request.
                if Instant::now() >= m.pause_end {
                    self.discard_move(m);
                    return;
                }
                obs::observe("elastic_reserve_seconds", m.start.elapsed().as_secs_f64());
                m.phase_start = Instant::now();
                m.stage = Stage::Freezing;
                self.send_move(MoveCommand::Freeze(m.plan.clone()));
                obs::count("elastic_freeze_total", 1);
            }
            MoveReceipt::Rejected(_) if source && matches!(m.stage, Stage::Reserving) => {
                self.discard_move(m);
                obs::count("elastic_reservation_rejected_total", 1);
                return;
            }
            // A seal or a published cut makes Thaw a no-op at the source.
            // Accept the matching receipt even if the soft timeout crossed it.
            MoveReceipt::Frozen(c)
                if source
                    && matches!(m.stage, Stage::Freezing | Stage::Thawing | Stage::Parking) =>
            {
                if m.stage == Stage::Parking && !c.direct.is_empty() {
                    self.movement.owners.insert(id, m);
                    return;
                }
                if c.cut.validate().is_err()
                    || c.cut.kv_cursor < m.plan.min_cursor
                    || c.bytes > m.reservation
                    || (c.cut.phase == CutPhase::Prompt) != m.prompt
                    || m.prompt == c.sealed_seq.is_some()
                    || self.cluster.replica(key.replica).is_none_or(|r| {
                        !r.healthy
                            || r.role_generation != key.generation
                            || r.replica_epoch != key.replica_epoch
                    })
                    || !self
                        .active
                        .get(&id)
                        .is_some_and(|s| s.owns_lease(key.lease))
                {
                    self.fail_move(m);
                    return;
                }
                if m.stage == Stage::Freezing {
                    obs::observe(
                        "elastic_freeze_seconds",
                        m.phase_start.elapsed().as_secs_f64(),
                    );
                }
                obs::count("elastic_checkpoint_bytes_total", c.bytes);
                m.checkpoint = Some(c);
                if m.direct {
                    if !self.begin_import(&mut m) {
                        self.fail_move(m);
                        return;
                    }
                } else {
                    self.retire_source(&mut m);
                    self.movement.parked += 1;
                    self.queue_resume(&mut m);
                }
            }
            MoveReceipt::Thawed(_) if source && m.stage == Stage::Parking => {
                self.discard_move(m);
                return;
            }
            MoveReceipt::Rejected(_) | MoveReceipt::Thawed(_)
                if source && matches!(m.stage, Stage::Freezing | Stage::Thawing) =>
            {
                obs::count("elastic_freeze_retries_total", 1);
                self.discard_move(m);
                return;
            }
            MoveReceipt::Ready(r)
                if target && m.stage == Stage::Importing && digest == Some(r.digest) =>
            {
                if m.pause_end <= Instant::now()
                    || self.cluster.node(key.node).is_none_or(|node| {
                        !node.healthy
                            || node.incarnation != key.incarnation
                            || node.control_addr.is_none()
                    })
                    || self.cluster.replica(key.replica).is_none_or(|rep| {
                        !rep.healthy
                            || rep.role_generation != key.generation
                            || rep.replica_epoch != key.replica_epoch
                    })
                    || (m.direct
                        && !self
                            .active
                            .get(&id)
                            .is_some_and(|s| s.owns_lease(m.source.lease)))
                {
                    self.fail_move(m);
                    return;
                }
                // A destination can be cordoned while installing an inactive
                // checkpoint. It has no writer yet. Wait for its abort receipt
                // before choosing a new seat under the same pause deadline.
                if self.cluster.node(key.node).unwrap().lifecycle != NodeLifecycle::Active
                    || self.cluster.replica(key.replica).unwrap().is_draining()
                {
                    self.abort_import(&mut m);
                } else {
                    self.commit_import(&mut m);
                }
            }
            MoveReceipt::Aborted(_) | MoveReceipt::Rejected(_)
                if target && matches!(m.stage, Stage::Importing | Stage::Aborting) =>
            {
                let (_, a, _) = m.target.take().unwrap();
                a.release(self, false);
                if m.cancelled {
                    self.cancel_settled(m);
                    return;
                }
                m.excluded.insert(key.replica);
                // Prefer another open peer immediately. A compatible but full
                // peer must not permanently exclude the only usable seat.
                m.retry_at = Some(Instant::now() + Duration::from_millis(100));
                if m.direct && m.can_park {
                    m.stage = Stage::Parking;
                    m.direct = false;
                    m.checkpoint = None;
                    self.send_move(MoveCommand::Park(m.source));
                } else {
                    self.queue_resume(&mut m);
                }
                obs::count("elastic_import_retries_total", 1);
            }
            MoveReceipt::Activated(r) if m.committed == Some(key) && digest == Some(r.digest) => {
                obs::observe(
                    "elastic_activate_seconds",
                    m.phase_start.elapsed().as_secs_f64(),
                );
                obs::observe("elastic_pause_seconds", m.start.elapsed().as_secs_f64());
                self.discard_move(m);
                return;
            }
            MoveReceipt::Failed(_)
                if !m.cancelled
                    && ((source && m.committed.is_none())
                        || target
                        || m.committed == Some(key)) =>
            {
                self.fail_move(m);
                return;
            }
            _ => {}
        }
        self.movement.owners.insert(id, m);
        self.movement.account();
    }

    fn cancel_settled(&mut self, m: Moving) {
        let id = m.source.req;
        self.discard_move(m);
        if self.active.contains_key(&id) {
            self.cancel_request(id);
        }
    }

    fn abort_import(&mut self, m: &mut Moving) {
        m.stage = Stage::Aborting;
        m.retry_at = Some(Instant::now() + Duration::from_millis(250));
        self.send_move(MoveCommand::Abort(m.target.as_ref().unwrap().0));
    }

    fn abort_move(&mut self, mut m: Moving) {
        if m.cancelled {
            self.movement.owners.insert(m.source.req, m);
            return;
        }
        m.cancelled = true;
        if matches!(m.stage, Stage::Importing | Stage::Aborting) {
            if m.stage == Stage::Importing {
                self.abort_import(&mut m);
            }
            self.movement.owners.insert(m.source.req, m);
        } else {
            // After commit the ordinary cancellation owns the target lease.
            // The node must return FinishLease even if activation is still queued.
            self.cancel_settled(m);
        }
    }

    pub(super) fn cancel_movement(&mut self, id: ReqId) -> bool {
        let Some(m) = self.movement.owners.remove(&id) else {
            return false;
        };
        self.abort_move(m);
        true
    }

    fn fail_move(&mut self, m: Moving) {
        self.fail_request(
            m.source.req,
            m.ingress.clone(),
            ApiError::unavailable("elastic_move_failed", "continuation could not be resumed"),
        );
        self.abort_move(m);
    }

    pub(super) fn undelivered_move(&mut self, cmd: &MoveCommand) {
        let key = cmd.key();
        if !self.valid_move_command(cmd) {
            return;
        }
        match cmd {
            MoveCommand::Reserve(_) | MoveCommand::Freeze(_) | MoveCommand::Import(_) => {
                self.on_move_receipt(MoveReceipt::Rejected(key))
            }
            MoveCommand::Activate(_) | MoveCommand::Park(_) => {
                self.on_move_receipt(MoveReceipt::Failed(key))
            }
            _ => {}
        }
    }

    // Resolve the logical owner before generic failure handling can replay
    // a prompt or drop a lease that still has a remote reader.
    pub(super) fn fail_moving_owners(
        &mut self,
        include_host: bool,
        lost: impl Fn(MoveKey) -> bool,
    ) {
        let ids: Vec<_> = self
            .movement
            .owners
            .iter()
            .filter_map(|(&id, m)| {
                if !include_host && !m.direct && m.checkpoint.is_some() && m.committed.is_none() {
                    return None;
                }
                lost(m.committed.unwrap_or(m.source)).then_some(id)
            })
            .collect();
        for id in ids {
            let Some(mut m) = self.movement.owners.remove(&id) else {
                continue;
            };
            if m.direct
                && matches!(m.stage, Stage::Importing | Stage::Aborting)
                && m.reader_hold.is_none()
                && self
                    .active
                    .get(&id)
                    .is_some_and(|s| s.owns_lease(m.source.lease))
            {
                let mut a = match self.active.remove(&id).unwrap() {
                    RequestState::Prefill(p) => {
                        m.media = p.job.media_blobs;
                        p.p
                    }
                    RequestState::Generation(g) => {
                        m.media = g.media;
                        g.d
                    }
                    RequestState::Cancelling(_) => unreachable!(),
                };
                a.retire(self);
                m.reader_hold = Some(a);
            }
            if m.cancelled {
                self.movement.owners.insert(id, m);
            } else {
                self.fail_move(m);
            }
        }
    }

    pub(super) fn check_moves(&mut self, now: Instant) {
        if self.movement.owners.is_empty() {
            return;
        }
        let mut retries = Vec::new();
        for m in self.movement.owners.values_mut() {
            if m.stage == Stage::Aborting {
                if m.retry_at.is_some_and(|t| t <= now) {
                    let key = m.target.as_ref().unwrap().0;
                    m.retry_at = None;
                    if self
                        .cluster
                        .node(key.node)
                        .is_some_and(|n| n.healthy && n.incarnation == key.incarnation)
                    {
                        retries.push(MoveCommand::Abort(key));
                        m.retry_at = Some(now + Duration::from_millis(250));
                    }
                }
                continue;
            }
            if m.stage == Stage::Committed
                && m.retry_at.is_some_and(|t| t <= now)
                && m.pause_end > now
            {
                let key = m.committed.unwrap();
                let checkpoint = m.checkpoint.as_ref().unwrap();
                if let Some(accepted_seq) = checkpoint.sealed_seq
                    && let Some(node) = self.cluster.node(key.node)
                    && node.incarnation == key.incarnation
                    && let Some(addr) = node.control_addr
                {
                    let grant = WriterGrant {
                        key,
                        proc_name: node.proc_name.clone(),
                        ep: addr.ep.0,
                        accepted_seq,
                    };
                    self.actions.push(RouterAction::GrantWriter {
                        ingress: m.ingress.clone(),
                        grant,
                    });
                }
                retries.push(MoveCommand::Activate(ActivateMoveReq {
                    key,
                    digest: checkpoint.digest,
                }));
                m.retry_at = Some(now + Duration::from_millis(250));
            }
            if m.stage == Stage::Freezing
                && m.pause_end.saturating_duration_since(now)
                    <= (m.pause_end - m.start).min(Duration::from_millis(200)) / 2
            {
                m.stage = Stage::Thawing;
                retries.push(MoveCommand::Thaw(m.source));
            }
        }
        for command in retries {
            self.send_move(command);
        }
        let expired: Vec<_> = self
            .movement
            .owners
            .iter()
            .filter(|(_, m)| {
                !m.cancelled
                    && (m.pause_end <= now
                        || (m.committed.is_none()
                            && self.cluster.node(m.source.node).is_none_or(|n| {
                                !n.healthy || n.incarnation != m.source.incarnation
                            })))
            })
            .map(|(&id, _)| id)
            .collect();
        for id in expired {
            if let Some(m) = self.movement.owners.remove(&id) {
                if matches!(m.stage, Stage::Reserving) {
                    self.discard_move(m);
                } else {
                    self.fail_move(m);
                }
            }
        }
    }
}

#[cfg(test)]
fn reserved_prompt() -> (
    Router<crate::defaults::DefaultRouterPolicy>,
    MoveKey,
    Instant,
    crate::PrefillRequestDirective,
) {
    use super::handoff_tests::{fixtures::make_job, register};
    let mut r = Router::new(
        crate::policy::defaults::default_policy(),
        RouterConfig::default(),
    );
    let replica = register(&mut r, "p", ReplicaRole::Prefill);
    register(&mut r, "d", ReplicaRole::Decode);
    let id = ReqId(99);
    assert!(
        r.submit_job(make_job(id.0, "model", vec![1; 17], vec![17]))
            .accepted
    );
    r.step();
    let RouterAction::RunPrefill { node_id, cmd } = r.take_actions().remove(0) else {
        panic!()
    };
    let source = MoveKey {
        req: id,
        sequence: 1,
        owner_epoch: 1,
        replica,
        lease: cmd.lease,
        replica_epoch: 0,
        generation: 0,
        node: node_id,
        incarnation: r.cluster.node(node_id).unwrap().incarnation,
    };
    let start = Instant::now();
    let end = start + Duration::from_secs(3);
    r.movement.reserved = 64;
    r.movement.owners.insert(
        id,
        Moving {
            source,
            prompt: true,
            work: None,
            ingress: cmd.job.ingress,
            tier: cmd.job.tier,
            plan: FreezeMoveReq {
                key: source,
                prompt: true,
                direct: false,
                min_cursor: 0,
                reservation: 64,
                max_requests: 1,
                max_bytes: 64,
            },
            pages: 2,
            start,
            phase_start: start,
            pause_end: end,
            reservation: 64,
            stage: Stage::Reserving,
            direct: false,
            checkpoint: None,
            can_park: true,
            media: Vec::new(),
            job: None,
            committed: None,
            reader_hold: None,
            target: None,
            excluded: HashSet::new(),
            retry_at: None,
            cancelled: false,
            resume: ResumeRef {
                unbounded: false,
                deadline: end,
                arrival: start,
                req: id,
                owner_epoch: 2,
                move_id: 1,
            },
        },
    );
    (r, source, end, cmd.directive)
}

#[cfg(test)]
fn parked_prompt() -> (
    Router<crate::defaults::DefaultRouterPolicy>,
    MoveKey,
    Instant,
) {
    let (mut r, source, end, directive) = reserved_prompt();
    let id = source.req;
    r.on_move_receipt(MoveReceipt::Reserved(source));
    r.check_moves(end - Duration::from_millis(50));
    assert!(r.valid_move_command(&MoveCommand::Thaw(source)));
    let frozen = MoveReceipt::Frozen(FreezeMoveDone {
        key: source,
        digest: [1; 32],
        directive,
        sealed_seq: None,
        descriptor: vec![1],
        payload_digest: [2; 32],
        payload_bytes: 4,
        bytes: 64,
        direct: vec![],
        cut: keel_engine_protocol::elastic::CutSummary {
            prompt_len: 17,
            generated_count: 0,
            kv_cursor: 8,
            protected_end: 0,
            pending_sample: None,
            phase: CutPhase::Prompt,
            state_digest: [3; 32],
        },
    });
    r.on_move_receipt(frozen.clone());
    r.on_move_receipt(frozen);
    r.on_move_receipt(MoveReceipt::Thawed(source));
    assert!(!r.valid_move_command(&MoveCommand::Thaw(source)));
    assert_eq!(r.parked_requests(), 1);
    assert_eq!(r.movement.queued().count(), 1);
    assert_eq!(r.resource_view().inflight.remote_prefills().count(), 0);
    assert_eq!(r.movement.deadline(), Some(end));
    assert_eq!(r.cache.live_lease_count(), 1);
    r.on_finish_lease(FinishLeaseMsg {
        req_id: id,
        lease: source.lease,
        outputs: 0,
        output_keys: vec![],
        error: None,
        physical_depth: 0,
        confirmed_tokens: 0,
    });
    assert_eq!(r.cache.live_lease_count(), 0);
    (r, source, end)
}

#[test]
fn master_handoff_requires_no_moving_or_parked_owners() {
    let (reserved, ..) = reserved_prompt();
    assert!(reserved.export_ops(Instant::now()).is_err());
    let (parked, ..) = parked_prompt();
    assert!(parked.export_ops(Instant::now()).is_err());
}

#[test]
fn parked_import_requests_its_footprint_and_retries_on_release() {
    let (mut r, source, _) = parked_prompt();
    let peer = super::handoff_tests::register(&mut r, "peer", ReplicaRole::Prefill);
    let rep = r.cluster.replica(peer).unwrap();
    let pool = rep.workspace_pool;
    let held = r
        .cache
        .admit(
            &r.cluster,
            &AdmitParams {
                domain: &rep.domain,
                workspace: pool,
                dst_node: rep.node_id,
                keys: &[],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 24,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    let mut m = r.movement.owners.remove(&source.req).unwrap();
    m.pages = 16;
    r.begin_workspace(Instant::now());
    assert!(!r.reserve_import_on(&mut m, vec![peer]));
    assert_eq!(r.workspace.plans[&(pool, KindId(0))].0.target_free, 16);
    assert!(!r.flush_reclaim());
    assert!(r.workspace.next_retry().is_some());
    r.cache.release(held.lease).unwrap();
    assert!(r.reserve_import_on(&mut m, vec![peer]));
    assert_eq!(m.target.as_ref().unwrap().0.replica, peer);
    r.discard_move(m);
    assert_eq!(r.cache.live_lease_count(), 0);
}

#[test]
fn frozen_crossing_soft_thaw_parks_once_and_retires_the_source_lease() {
    use super::handoff_tests::register;
    let (mut r, source, end) = parked_prompt();
    let id = source.req;

    // Reserve a real target lease and reject the import before activation.
    let peer = register(&mut r, "peer", ReplicaRole::Prefill);
    let rep = r.cluster.replica(peer).unwrap();
    let mut m = r.movement.owners.remove(&id).unwrap();
    let admit = r
        .cache
        .admit(
            &r.cluster,
            &AdmitParams {
                domain: &rep.domain,
                workspace: rep.workspace_pool,
                dst_node: rep.node_id,
                keys: &[],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: m.pages,
                private_slots: &[],
                snapshots: None,
                accounted_pages: m.pages,
            },
            |_, _| None,
        )
        .unwrap();
    let key = MoveKey {
        node: rep.node_id,
        replica: peer,
        lease: admit.lease,
        incarnation: r.cluster.node(rep.node_id).unwrap().incarnation,
        owner_epoch: 3,
        ..source
    };
    let mut a = Allocation::acquire(
        &mut r,
        id,
        m.tier.clone(),
        key.node,
        peer,
        &admit,
        Charge::Prefill,
    );
    a.charge_prefill(&mut r, m.pages, None);
    m.target = Some((key, a, admit.into()));
    r.movement.ready.remove(true, &m.tier, m.resume);
    assert!(r.begin_import(&mut m));
    r.movement.owners.insert(id, m);
    {
        let view = r.resource_view();
        assert_eq!(view.inflight.queued_resumes().count(), 0);
        let mut active = view.inflight.remote_prefills();
        let import = active.next().unwrap();
        assert_eq!((import.producer, import.lease), (peer, key.lease));
        assert_eq!(import.importing_remaining, Some(9));
        assert!(!import.bound && active.next().is_none());
    }
    r.on_move_receipt(MoveReceipt::Rejected(key));
    assert_eq!(r.resource_view().inflight.remote_prefills().count(), 0);
    assert_eq!(r.movement.queued().count(), 1);
    assert_eq!(r.cache.live_lease_count(), 0);
    r.check_moves(end);
    assert!(!r.contains_request(id));
    assert_eq!(r.movement.ready.candidates(true).count(), 0);
    assert_eq!((r.parked_requests(), r.movement.reserved), (0, 0));
}

#[test]
fn role_change_retires_preflight_wakeup_on_send_or_loss() {
    use super::handoff_tests::register;
    use crate::resource::MoveLimits;
    use crate::wire::AdminReplicaRoleReq;

    for lost in [true, false] {
        let mut router = Router::new(
            crate::defaults::default_policy(),
            RouterConfig {
                heartbeat_timeout: None,
                reclaim_interval: Duration::ZERO,
                ..Default::default()
            },
        );
        let rid = register(&mut router, "draining", ReplicaRole::Decode);
        router
            .request_role_change(AdminReplicaRoleReq {
                restart: false,
                replica_id: rid,
                expected_generation: 0,
                role: ReplicaRole::Prefill,
                tier: None,
            })
            .unwrap();
        // A replica without negotiated exact resume must never wake for migration.
        router.start_evacuation(rid, MoveLimits::default());
        assert!(router.next_deadline().is_none());

        let now = Instant::now();
        let retry_at = now + PREFLIGHT_RETRY;
        router.role_changes.get_mut(&rid).unwrap().evacuation = Some(DeferredEvacuation {
            retry_at,
            backoff: PREFLIGHT_RETRY * 2,
            limits: MoveLimits::default(),
            replica_epoch: 0,
            cursor: 0,
            release_cursor: 0,
        });
        assert_eq!(router.next_deadline(), Some(retry_at));
        router.retry_evacuation(rid, now);
        assert_eq!(router.next_deadline(), Some(retry_at));
        if lost {
            router.cluster.replica_mut(rid).unwrap().healthy = false;
        }
        router.drive_role_changes(now);
        if !lost {
            let actions = router.take_actions();
            let [RouterAction::SetReplicaRole(cmd)] = actions.as_slice() else {
                panic!("expected a drained role change")
            };
            router.on_replica_role_applied(cmd);
        }
        assert!(router.next_deadline().is_none());
        assert_eq!(router.moving_requests(), 0);
    }
}

#[test]
fn fixed_tp_footprint_counts_every_rank_and_excludes_private_state() {
    let mut caps = super::handoff_tests::fixtures::test_caps("model", 4);
    let mut kind = caps.kv_kinds.pop().unwrap();
    kind.ranks = (0..4)
        .map(|rank| {
            let mut spec = kind.ranks[0].clone();
            spec.rank = rank;
            spec
        })
        .collect();
    let mut handoff = kind.clone();
    handoff.id = KindId(1);
    handoff.coverage = Coverage::Handoff;
    handoff.ranks.truncate(1);
    let mut kinds = vec![kind, handoff];
    assert_eq!(page_footprint(&kinds, 4), Some(4096));
    let src = kinds.clone();
    kinds[0].ranks[3].packing = "other".into();
    assert!(!same_layout(&src, &kinds));
    kinds[0].ranks[3].packing.clear();
    kinds[0].ranks[3].rank = 1;
    assert_eq!(page_footprint(&kinds, 4), None);
    kinds[0].ranks[3].rank = 3;
    kinds[0].schema.rank_groups = vec![vec![0, 1], vec![2, 3]];
    assert_eq!(page_footprint(&kinds, 4), None);
}

#[test]
fn late_reservation_cannot_freeze_or_fail_a_running_prompt() {
    let (mut r, key, _, _) = reserved_prompt();
    let now = Instant::now();
    r.movement.owners.get_mut(&key.req).unwrap().pause_end = now;
    r.on_move_receipt(MoveReceipt::Reserved(key));
    r.on_move_receipt(MoveReceipt::Reserved(key));
    r.check_moves(now);
    assert_eq!(r.moving_requests(), 0);
    assert_eq!(r.movement.reserved, 0);
    assert!(r.active[&key.req].owns_lease(key.lease));
    assert_eq!(r.cache.live_lease_count(), 1);
    assert!(
        matches!(&r.take_actions()[..],[RouterAction::Elastic(cmd)] if matches!(cmd.as_ref(), MoveCommand::Retire(k) if *k==key))
    );
}

#[test]
fn sparse_incumbents_keep_stable_lease_handles_after_compaction_and_spill() {
    let mut rows = Incumbents::new(4);
    let mut owners = BTreeMap::new();
    for id in 0..4096 {
        owners.insert(id, rows.acquire(ReqId(id)));
    }
    for id in (0..4096).step_by(2) {
        rows.release(owners.remove(&id).unwrap());
    }
    for id in 4096..6144 {
        owners.insert(id, rows.acquire(ReqId(id)));
    }
    assert_eq!(
        rows.requests().map(|r| r.0).collect::<BTreeSet<_>>(),
        owners.keys().copied().collect::<BTreeSet<_>>()
    );
    for (id, slot) in owners {
        if id != 4095 {
            rows.release(slot);
        }
    }
    assert_eq!(rows.requests().collect::<Vec<_>>(), [ReqId(4095)]);
}

#[test]
fn target_drain_crossing_ready_keeps_the_checkpoint_until_the_reader_retires() {
    use super::handoff_tests::register;
    for cancel in [false, true] {
        let (mut r, source, end) = parked_prompt();
        let id = source.req;
        let peer = register(&mut r, "peer", ReplicaRole::Prefill);
        let node = r.cluster.replica(peer).unwrap().node_id;
        let link = keel_link::Link::new(Default::default()).unwrap();
        let endpoint = link.endpoint("peer", Default::default()).unwrap();
        r.cluster.node_mut(node).unwrap().control_addr = Some(endpoint.addr());
        let mut m = r.movement.owners.remove(&id).unwrap();
        assert!(r.reserve_import_on(&mut m, vec![peer]));
        let key = m.target.as_ref().unwrap().0;
        r.movement.ready.remove(true, &m.tier, m.resume);
        assert!(r.begin_import(&mut m));
        r.movement.owners.insert(id, m);
        r.take_actions();

        r.cluster.replica_mut(peer).unwrap().admin_draining = true;
        let ready = MoveReceipt::Ready(ActivateMoveReq {
            key,
            digest: [1; 32],
        });
        r.on_move_receipt(ready.clone());
        r.on_move_receipt(ready.clone());
        assert!(matches!(r.take_actions().as_slice(),
            [RouterAction::Elastic(cmd)] if matches!(cmd.as_ref(), MoveCommand::Abort(k) if k == &key)));
        let retry = r.movement.deadline().unwrap();
        assert!(retry < end);
        r.check_moves(retry);
        assert!(matches!(r.take_actions().as_slice(),
            [RouterAction::Elastic(cmd)] if matches!(cmd.as_ref(), MoveCommand::Abort(k) if k == &key)));
        if cancel {
            r.cancel_job(id);
        }
        assert_eq!(r.movement.queued().count(), 0);
        assert_eq!(r.cache.live_lease_count(), 1);
        r.on_move_receipt(MoveReceipt::Aborted(key));
        r.on_move_receipt(ready);
        assert_eq!(r.movement.queued().count(), usize::from(!cancel));
        assert_eq!(r.parked_requests(), usize::from(!cancel));
        assert_eq!(r.cache.live_lease_count(), 0);
        if !cancel {
            r.cancel_job(id);
        }
        assert_eq!(r.moving_requests(), 0);
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Slots {
    ids: Vec<(ReqId, u32)>,
    free: Vec<u32>,
}

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct MovementImage {
    index: BTreeMap<ReplicaId, Slots>,
    sequence: u64,
    dispatch: u64,
}

impl Movement {
    pub(super) fn preflight(&self) -> Result<(), String> {
        if !self.owners.is_empty()
            || self.parked != 0
            || self.reserved != 0
            || self.ready.waits.next().is_some()
            || self.ready.candidates(false).next().is_some()
            || self.ready.candidates(true).next().is_some()
        {
            return Err("elastic movement, parked request or resume pending".into());
        }
        Ok(())
    }

    pub(super) fn migration_image(&self) -> MovementImage {
        let index = self
            .index
            .iter()
            .map(|(&id, slots)| {
                (
                    id,
                    Slots {
                        ids: slots.ids.clone(),
                        free: slots.free.clone(),
                    },
                )
            })
            .collect();
        MovementImage {
            index,
            sequence: self.sequence,
            dispatch: self.dispatch,
        }
    }

    pub(super) fn from_image<P: RouterPolicy>(
        image: MovementImage,
        router: &Router<P>,
    ) -> Result<Self, String> {
        let mut state = Self {
            sequence: image.sequence,
            dispatch: image.dispatch,
            ..Self::default()
        };
        if image.index.len() != router.resources.len()
            || router
                .cluster
                .all_replicas()
                .any(|r| !image.index.contains_key(&r.id))
        {
            return Err("incomplete replica owner index".into());
        }
        let mut expected = HashMap::new();
        for (rid, slots) in image.index {
            if !router.resources.contains_key(&rid) || router.cluster.replica(rid).is_none() {
                return Err("orphaned replica owner index".into());
            }
            let count = slots
                .ids
                .len()
                .checked_add(slots.free.len())
                .ok_or("slot count overflow")?;
            let mut positions = vec![u32::MAX; count];
            // The next allocation must pop the same slot, and a future
            // evacuation must visit incumbents in the same dense order.
            for (position, (req, slot)) in slots.ids.iter().copied().enumerate() {
                let dst = positions
                    .get_mut(slot as usize)
                    .ok_or("invalid incumbent slot")?;
                if *dst != u32::MAX {
                    return Err("duplicate incumbent slot".into());
                }
                *dst = u32::try_from(position).map_err(|_| "incumbent position overflow")?;
                expected.insert((rid, slot), req);
            }
            for &slot in &slots.free {
                let dst = positions
                    .get_mut(slot as usize)
                    .ok_or("invalid free slot")?;
                if *dst != u32::MAX {
                    return Err("multiply owned free slot".into());
                }
                *dst = 0;
            }
            state.index.insert(
                rid,
                Incumbents {
                    ids: slots.ids,
                    positions,
                    free: slots.free,
                },
            );
        }
        let mut check = |id: ReqId, a: &Allocation| -> Result<(), String> {
            if let Some(slot) = a.owner_slot
                && expected.remove(&(a.replica, slot)) != Some(id)
            {
                return Err("allocation owner slot does not match incumbent".into());
            }
            Ok(())
        };
        for (&id, job) in &router.active {
            match job {
                RequestState::Prefill(p) => {
                    check(id, &p.p)?;
                    if let Some(d) = p.binding.as_ref().and_then(|b| b.d.as_ref()) {
                        check(id, d)?;
                    }
                }
                RequestState::Generation(g) => check(id, &g.d)?,
                RequestState::Cancelling(Fence::Single(d) | Fence::Pull { d, .. }) => check(id, d)?,
                RequestState::Cancelling(Fence::Push { p, d, .. }) => {
                    check(id, p)?;
                    check(id, d)?;
                }
                RequestState::Cancelling(Fence::Offload { .. }) => {}
            }
        }
        for (&id, a) in &router.retiring {
            check(id, a)?;
        }
        if !expected.is_empty() {
            return Err("incumbent has no allocation".into());
        }
        Ok(state)
    }
}
