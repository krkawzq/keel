//! The router owns reservation and publication. An engine completion never grants
//! permission to reuse an address after the associated lease has ended.
use super::*;
use crate::{PreprocessedJob, ReplicaState};
use keel_engine_protocol::{Capabilities, ModelIdentity};
use keel_pages::catalog::{CheckpointKey, CheckpointRead, ReqNodeId};
use keel_scheduling::kv::{
    RestorePlan, RestorePolicy, ResumeInput, TailCopySource, can_restore, plan_checkpoint,
    plan_restore, restore,
};
use keel_scheduling::prefix::MediaInput;

type FrontierDestination = (NodeId, u64, Vec<(KindId, RegionId)>);

#[derive(serde::Serialize, serde::Deserialize)]
pub(super) struct Session {
    read: Option<(CheckpointRead, ReqNodeId)>,
    publish: CheckpointKey,
    keys: Vec<PageKey>,
    independent: bool,
    ready: bool,
    published: bool,
}

impl DomainCache {
    fn frontier_metrics(&self) -> keel_scheduling::metrics::FrontierObservabilityMetrics {
        let mut obs = self.frontier_obs;
        obs.directory = self.dir.frontiers().metrics();
        for pool in self.frontier_pools.values() {
            let (bytes, groups) = match pool.tier {
                pages::FrontierTier::HostLocal => (
                    &mut obs.allocated_frontier_bytes_host_local,
                    &mut obs.allocated_frontier_groups_host_local,
                ),
                pages::FrontierTier::HostPool => (
                    &mut obs.allocated_frontier_bytes_host_pool,
                    &mut obs.allocated_frontier_groups_host_pool,
                ),
            };
            *bytes = bytes.saturating_add(pool.actual_bytes);
            *groups = groups.saturating_add(pool.groups);
        }
        obs
    }

    pub(super) fn add_region(
        &mut self,
        kind: KindId,
        slots: u32,
        workspace: bool,
    ) -> Result<pages::RegionId, ClusterCacheError> {
        let rid = self
            .dir
            .add_region_recycling(pages::KindId(kind.0), slots)?;
        if let Some(Some(config)) = self.arenas.get(kind.0 as usize) {
            config.configure(&mut self.dir, rid, slots, workspace)?;
        }
        Ok(rid)
    }

    pub(super) fn publish_session_checkpoint(&mut self, lease: LeaseId, native: pages::LeaseId) {
        // When dedicated host frontier pools are enabled for this domain, never
        // retain idle GPU checkpoints in workspace memory.
        if !self.frontier_pools.is_empty() {
            return;
        }
        let Some(session) = self.sessions.get_mut(&lease) else {
            return;
        };
        if !session.ready || session.published {
            return;
        }
        let Some(view) = self.dir.lease(native) else {
            return;
        };
        if !session.independent && view.depth() as usize != session.keys.len() {
            return;
        }
        let kinds = self.domain.kinds_with(Coverage::Handoff);
        let states: Option<Vec<_>> = kinds
            .map(|kind| {
                view.private()
                    .iter()
                    .copied()
                    .find(|s| self.dir.region_kind(s.region()) == Some(pages::KindId(kind.0)))
            })
            .collect();
        if let Some(states) = states {
            // Saving is optional. A lost parent or a draining region may
            // invalidate the checkpoint without invalidating the output.
            if self
                .dir
                .checkpoint(
                    native,
                    session.publish,
                    &session.keys,
                    &states,
                    session.independent,
                    session.read.as_ref().map(|r| r.1),
                )
                .is_ok()
            {
                session.published = true;
            }
        }
    }

    pub(super) fn finish_session(&mut self, lease: LeaseId, native: pages::LeaseId) {
        // The node fences every accepted write before retiring its lease.
        // Also collect grants whose RPC reply never reached the node.
        if let Some(writers) = self.frontier_writers.remove(&lease) {
            for (grant, _) in writers {
                let _ = self.dir.abort_frontier_write(grant, true);
            }
        }
        self.publish_session_checkpoint(lease, native);
        if let Some(session) = self.sessions.remove(&lease)
            && let Some((read, _)) = session.read
        {
            let _ = self.dir.finish_checkpoint_read(read);
        }
        if let Some(fr) = self.frontier_reads.remove(&lease) {
            let _ = self.dir.unpin_frontier_read(fr.read_pin);
            if let Some(fork_pin) = fr.fork_page_pin {
                let _ = self.dir.unpin_prefix(fork_pin);
            }
        }
        self.lease_prompt_full_pages.remove(&lease);
        self.finish_writer(lease);
        if self.prefill_heads.remove(&lease)
            && let Ok(copies) = self.dir.retain_hot_prefix(native)
            && copies > 0
            && keel_observability::enabled()
        {
            keel_observability::count("kv_workspace_backups_retained_total", copies.into());
        }
    }
}

impl ClusterCache {
    pub(crate) fn check_identity(
        &self,
        domain: &CacheDomain,
        identity: Option<&ModelIdentity>,
    ) -> Result<(), ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Ok(());
        };
        let prior = &self.domains[idx];
        if !prior.contracts.is_empty()
            && !keel_scheduling::placement::same_prefix_identity(
                prior.identity.as_deref(),
                identity,
            )
        {
            return Err(ClusterCacheError::Other(
                "cache domain collision: inconsistent prefix identity".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn configure_managed(
        &mut self,
        caps: &Capabilities,
        identity: Option<&ModelIdentity>,
    ) -> Result<(), ClusterCacheError> {
        let domain = CacheDomain::of(caps);
        self.check_identity(&domain, identity)?;
        self.configure_schema(caps)?;
        let idx = self.ensure_domain(&domain);
        let dom = &mut self.domains[idx];
        if let Some(identity) = identity {
            dom.identity
                .get_or_insert_with(|| Box::new(identity.clone()));
        }
        Ok(())
    }

    // Persistent tiers outlive the last serving replica of a layout.
    pub(crate) fn check_contract(&self, caps: &Capabilities) -> Result<(), ClusterCacheError> {
        if let Some(&idx) = self.domain_index.get(&CacheDomain::of(caps))
            && self.domains[idx]
                .contracts
                .iter()
                .any(|prior| !caps.shares_prefix_domain(prior))
        {
            return Err(ClusterCacheError::Other(
                "incompatible retained KV layout or format".into(),
            ));
        }
        Ok(())
    }

    pub fn configure_schema(&mut self, caps: &Capabilities) -> Result<(), ClusterCacheError> {
        self.check_contract(caps)?;
        let idx = self.ensure_domain(&CacheDomain::of(caps));
        let dom = &mut self.domains[idx];
        let configs: Vec<_> = caps
            .kv_kinds
            .iter()
            .map(|k| ArenaConfig::from_caps(caps, k.id))
            .collect();
        if !dom.arenas.is_empty()
            && dom.arenas.iter().zip(&configs).any(|(a, b)| {
                a.map(|mut v| {
                    v.budget = None;
                    v
                }) != b.map(|mut v| {
                    v.budget = None;
                    v
                })
            })
        {
            return Err(ClusterCacheError::Other(
                "conflicting arena storage in cache domain".into(),
            ));
        }
        if !dom
            .contracts
            .iter()
            .any(|prior| caps.same_prefix_layout(prior))
        {
            dom.contracts.push(caps.clone());
        }
        dom.arenas = configs;
        Ok(())
    }

    /// Read-only cost estimate using the shared pure restore planner. Admission probes
    /// again after reserving the destination because creating room can evict the predicted checkpoint.
    pub fn projected_resume(
        &self,
        cluster: &ClusterState,
        rep: &ReplicaState,
        entry: &crate::PrefillQueueEntry,
        matched: u32,
    ) -> u64 {
        let job = &entry.job;
        let policy = RestorePolicy::from_caps(&rep.capabilities);
        let protected_end = u64::from(matched) * u64::from(rep.domain.page_tokens);
        let spans: Vec<(u32, u32)> = job
            .media_spans
            .iter()
            .map(|m| (m.start_token, m.end_token))
            .collect();
        let frontier = self.has_frontier_pools(&rep.domain);
        let min_frontier = u64::from(self.min_frontier_branch_tokens);
        if frontier
            && keel_scheduling::kv::can_checkpoint(&rep.capabilities)
            && can_restore(&job.sampling)
            && let Some(scope) = entry.checkpoint_scope
            && let Some(matches) = self.evaluate_host_frontiers(cluster, rep, job, scope, matched)
            && !matches.is_empty()
        {
            let (plan, selected) = keel_scheduling::kv::select_best_frontier_restore(
                &policy,
                job.tokens.len() as u64,
                protected_end,
                &spans,
                &matches,
            );
            if selected.is_some() && (min_frontier == 0 || plan.cursor >= min_frontier) {
                return plan.cursor;
            }
        }
        if !frontier
            && keel_scheduling::kv::can_checkpoint(&rep.capabilities)
            && can_restore(&job.sampling)
            && let Some(scope) = entry.checkpoint_scope
            && let Some((_, Some(key))) =
                self.checkpoint_candidates(cluster, rep, job, scope, matched)
            && let Some(plan) = plan_checkpoint(
                &policy,
                key.position,
                protected_end,
                job.tokens.len() as u64,
                &spans,
            )
        {
            return plan.cursor;
        }
        if rep.capabilities.replay.is_none() {
            return 0;
        }
        plan_restore(&policy, job.tokens.len() as u64, protected_end, &spans, &[]).cursor
    }

    pub(crate) fn frontier_anchor_status(
        &self,
        rep: &ReplicaState,
        job: &PreprocessedJob,
        matched: u32,
        scope: u128,
    ) -> Option<(usize, bool)> {
        let dom = &self.domains[*self.domain_index.get(&rep.domain)?];
        let key = *job.page_keys.get(matched.checked_sub(1)? as usize)?;
        let anchor = pages::FrontierAnchor::Page {
            key,
            incarnation: dom.dir.page_incarnation(key)?,
        };
        let input = ResumeInput::new(
            &rep.capabilities,
            &job.tenant,
            &job.tokens,
            &job.page_keys,
            &[],
        );
        Some(dom.dir.frontiers().anchor_status(
            scope,
            input.format,
            keel_scheduling::kv::frontier_tp_layout(&rep.capabilities),
            anchor,
        ))
    }

    fn evaluate_host_frontiers(
        &self,
        cluster: &ClusterState,
        rep: &ReplicaState,
        job: &PreprocessedJob,
        scope: u128,
        matched: u32,
    ) -> Option<Vec<keel_scheduling::kv::ResolvedFrontierMatch>> {
        let idx = *self.domain_index.get(&rep.domain)?;
        let dom = &self.domains[idx];
        if !dom.frontier_admissions_enabled || dom.frontier_pools.is_empty() {
            return None;
        }
        let policy = RestorePolicy::from_caps(&rep.capabilities);
        if !policy.can_reach_frontier(
            matched,
            job.tokens.len() as u64,
            self.min_frontier_branch_tokens,
        ) || job.tokens.len() / rep.domain.page_tokens.max(1) as usize > job.page_keys.len()
        {
            return None;
        }
        let media: Vec<_> = job
            .media_spans
            .iter()
            .map(|m| MediaInput {
                span: (m.start_token, m.end_token),
                digest: m.media_id,
            })
            .collect();
        let mut input = ResumeInput::new(
            &rep.capabilities,
            &job.tenant,
            &job.tokens,
            &job.page_keys,
            &media,
        );
        input.scope = scope;
        let min_frontier = u64::from(self.min_frontier_branch_tokens);
        let matches: Vec<_> = keel_scheduling::kv::evaluate_frontier_candidates(
            &dom.dir,
            &policy,
            &rep.capabilities,
            scope,
            input.format,
            &job.tokens,
            &job.page_keys,
            &media,
            matched,
            32,
            |tier, node, sealed_fork| {
                // Verify transport reachability from a pool on `node`/`tier` to `rep`.
                let pool_reachable = dom.frontier_pools.values().any(|p| {
                    p.tier == tier
                        && p.node.0 == node.0
                        && p.snapshot_regions
                            .iter()
                            .chain(&p.tail_regions)
                            .all(|&(kind, src)| {
                                rep.workspace_regions
                                    .get(usize::from(kind.0))
                                    .is_some_and(|&dst| cluster.can_transfer(src, dst))
                            })
                });
                if !pool_reachable {
                    return None;
                }
                if let Some((fork_key, fork_inc)) = sealed_fork {
                    let copies = dom.dir.page_copies(fork_key, fork_inc)?;
                    for kind in dom.domain.kinds_with(Coverage::EveryPage) {
                        let dst = *rep.workspace_regions.get(usize::from(kind.0))?;
                        let pk = pages::KindId(kind.0);
                        let reachable = copies.iter().any(|&(k, s)| {
                            k == pk
                                && dom
                                    .regions
                                    .get(s.region())
                                    .is_some_and(|src| cluster.can_transfer(src, dst))
                        });
                        if !reachable {
                            return None;
                        }
                    }
                }
                let same_node = rep.node_id.0 == node.0;
                Some(match (tier, same_node) {
                    (pages::FrontierTier::HostLocal, true) => 1,
                    (pages::FrontierTier::HostLocal, false) => 2,
                    (pages::FrontierTier::HostPool, true) => 3,
                    (pages::FrontierTier::HostPool, false) => 4,
                })
            },
        )
        .into_iter()
        .filter(|m| min_frontier == 0 || m.candidate.common_prefix_end >= min_frontier)
        .collect();
        Some(matches)
    }

    fn checkpoint_candidates(
        &self,
        cluster: &ClusterState,
        rep: &ReplicaState,
        job: &PreprocessedJob,
        scope: u128,
        matched: u32,
    ) -> Option<(CheckpointKey, Option<CheckpointKey>)> {
        let idx = *self.domain_index.get(&rep.domain)?;
        let dom = &self.domains[idx];
        let dir = &dom.dir;
        let media: Vec<_> = job
            .media_spans
            .iter()
            .map(|m| MediaInput {
                span: (m.start_token, m.end_token),
                digest: m.media_id,
            })
            .collect();
        let mut input = ResumeInput::new(
            &rep.capabilities,
            &job.tenant,
            &job.tokens,
            &job.page_keys,
            &media,
        );
        if rep.domain.page_tokens == 0 || rep.domain.page_tokens != rep.capabilities.page_tokens {
            return None;
        }
        input.scope = scope;
        let publish = input.key(job.tokens.len() as u64)?;
        if !can_restore(&job.sampling) {
            return Some((publish, None));
        }
        let width = u64::from(rep.domain.page_tokens);
        let independent = !rep.capabilities.has_page_cache();
        let protected_end = u64::from(matched) * width;
        let upper = if independent {
            input.max_position()
        } else {
            input
                .max_position()
                .min((u64::from(matched) + 1) * width - 1)
        };
        let candidate = dir
            .checkpoint_positions(scope, input.format, upper)
            .take(32)
            .take_while(|&p| independent || (p / width <= u64::from(matched) && p >= protected_end))
            .filter(|&p| input.valid(p))
            .filter_map(|p| input.key(p))
            .find(|&key| {
                dir.peek_checkpoint(key).is_some_and(|cp| {
                    // Reject gap or missing tail past protected_end, or tail overwrite below R.
                    if !independent {
                        let index = key.position / width;
                        let tail = key.position % width;
                        if !cp.tail.is_empty() && (index != u64::from(matched) || tail == 0) {
                            return false;
                        }
                        if cp.tail.is_empty() && key.position > protected_end {
                            return false;
                        }
                    }
                    cp.states.iter().chain(&cp.tail).all(|&(kind, slot)| {
                        let Some(src) = dom.regions.get(slot.region()) else {
                            return false;
                        };
                        rep.workspace_regions
                            .get(usize::from(kind.0))
                            .is_some_and(|&dst| cluster.can_transfer(src, dst))
                    })
                })
            });
        Some((publish, candidate))
    }

    pub(crate) fn prepare_session(
        &mut self,
        cluster: &ClusterState,
        rep: &ReplicaState,
        job: &PreprocessedJob,
        scope: u128,
        grant: &mut AdmitResult,
        allow_host_frontier: bool,
    ) -> Option<RestorePlan> {
        if self.has_frontier_pools(&rep.domain) {
            return if allow_host_frontier && can_restore(&job.sampling) {
                self.prepare_host_frontier_session(cluster, rep, job, scope, grant)
            } else {
                None
            };
        }
        let idx = *self.lease_to_domain.get(&grant.lease)?;
        let (publish, keys) =
            self.checkpoint_candidates(cluster, rep, job, scope, grant.matched_pages)?;
        let dom = &mut self.domains[idx];
        let native = *dom.leases.get(&grant.lease)?;
        let independent = !rep.capabilities.has_page_cache();
        let mut session = Session {
            read: None,
            publish,
            keys: job.page_keys.clone(),
            independent,
            ready: false,
            published: false,
        };
        let mut planned = None;
        if let Some(g) = restore(
            &mut dom.dir,
            native,
            keys,
            grant.matched_pages,
            rep.domain.page_tokens,
            independent,
        ) {
            let policy = RestorePolicy::from_caps(&rep.capabilities);
            let protected_end = u64::from(grant.matched_pages) * u64::from(rep.domain.page_tokens);
            let spans: Vec<(u32, u32)> = job
                .media_spans
                .iter()
                .map(|m| (m.start_token, m.end_token))
                .collect();
            let Some(plan) = plan_checkpoint(
                &policy,
                g.position,
                protected_end,
                job.tokens.len() as u64,
                &spans,
            ) else {
                let _ = dom.dir.finish_checkpoint_read(g.read);
                dom.sessions.insert(grant.lease, session);
                return None;
            };
            // Keep mandatory loads intact if any checkpoint endpoint is gone.
            // Delay changing private lengths until the whole plan resolves.
            let start = grant.owned_loads.len();
            grant.owned_loads.reserve(g.copies.len());
            for (kind, anchor, src, dst) in g.copies {
                let Some(copy) = dom.copy(cluster, kind, anchor, src, dst) else {
                    grant.owned_loads.truncate(start);
                    let _ = dom.dir.finish_checkpoint_read(g.read);
                    dom.sessions.insert(grant.lease, session);
                    return None;
                };
                grant.owned_loads.push(copy);
            }
            for copy in &grant.owned_loads[start..] {
                if let Some(s) = copy.src.span
                    && let Some((_, p)) =
                        grant.private_slots.iter_mut().find(|(_, p)| *p == copy.dst)
                    && let Some(d) = &mut p.span
                {
                    d.len = s.len;
                }
            }
            dom.checkpoint_grants = dom.checkpoint_grants.saturating_add(1);
            planned = Some(plan);
            session.read = Some((g.read, g.parent));
        }
        dom.sessions.insert(grant.lease, session);
        planned
    }

    pub(crate) fn checkpoint_ready(&mut self, lease: LeaseId) {
        if let Some(&idx) = self.lease_to_domain.get(&lease) {
            let dom = &mut self.domains[idx];
            if let Some(session) = dom.sessions.get_mut(&lease) {
                session.ready = true;
            }
            if let Some(&native) = dom.leases.get(&lease) {
                dom.publish_session_checkpoint(lease, native);
            }
        }
    }

    /// Recovery plans issued, independent of completed execution and billing.
    pub fn checkpoint_grants(&self, domain: &CacheDomain) -> u64 {
        self.domain_index
            .get(domain)
            .map_or(0, |&idx| self.domains[idx].checkpoint_grants)
    }

    /// Per-rank figures. Reservations include padding and outstanding writes.
    pub fn workspace_arenas(&self, rep: &ReplicaState) -> Vec<crate::wire::ArenaStatus> {
        let Some(&(idx, pool)) = self.global_to_native_pool.get(&rep.workspace_pool) else {
            return Vec::new();
        };
        let dir = &self.domains[idx].dir;
        rep.workspace_regions
            .iter()
            .filter_map(|&region| {
                let id = self.resolve_native_region(idx, region).ok()?;
                let stats = dir.arena_stats(id)?;
                Some(crate::wire::ArenaStatus {
                    kind: KindId(dir.region_kind(id)?.0),
                    capacity_bytes: stats.capacity_bytes,
                    reserved_bytes: stats.reserved_bytes,
                    valid_bytes: stats.valid_bytes,
                    largest_free: stats.largest_free,
                    evacuating_bytes: dir.byte_quota(pool, id)?.evacuating,
                })
            })
            .collect()
    }

    pub fn total_gpu_checkpoints(&self) -> usize {
        self.global_to_native_pool
            .values()
            .map(|&(idx, p)| self.domains[idx].dir.checkpoint_count(p))
            .sum()
    }

    pub fn checkpoint_count(&self, pool: PoolId) -> usize {
        self.global_to_native_pool
            .get(&pool)
            .map_or(0, |&(idx, p)| self.domains[idx].dir.checkpoint_count(p))
    }

    /// P and D are separate control peers. Copy lengths from the producer's
    /// fenced directory entries even if Decode has not yet acknowledged the push.
    pub(crate) fn commit_pushed_pages(
        &mut self,
        p: LeaseId,
        d: LeaseId,
        range: std::ops::Range<usize>,
    ) -> Result<(), ClusterCacheError> {
        let idx = *self
            .lease_to_domain
            .get(&p)
            .ok_or(ClusterCacheError::UnknownLease(p))?;
        let dom = &mut self.domains[idx];
        let producer = *dom
            .leases
            .get(&p)
            .ok_or(ClusterCacheError::UnknownLease(p))?;
        let decoder = *dom
            .leases
            .get(&d)
            .ok_or(ClusterCacheError::UnknownLease(d))?;
        for k in dom.domain.kinds_with(Coverage::EveryPage) {
            if !matches!(dom.arenas.get(k.0 as usize), Some(Some(_))) {
                continue;
            }
            let k = pages::KindId(k.0);
            for i in range.clone() {
                let page = |lease| dom.dir.lease(lease)?.table(k)?.get(i).copied();
                let src = page(producer).ok_or(ClusterCacheError::Broken)?;
                let dst = page(decoder).ok_or(ClusterCacheError::Broken)?;
                let span = dom.dir.span(src).ok_or(ClusterCacheError::Broken)?;
                let grant = dom.dir.span(dst).ok_or(ClusterCacheError::Broken)?;
                dom.dir
                    .commit_span(decoder, dst, grant.generation, span.len)?;
            }
        }
        Ok(())
    }

    pub fn commit_span(&mut self, lease: LeaseId, slot: SlotRef) -> Result<(), ClusterCacheError> {
        let result = self.commit_write(lease, slot);
        if result.is_err() {
            self.invalidate_publication(lease);
        }
        result
    }

    fn commit_write(&mut self, lease: LeaseId, slot: SlotRef) -> Result<(), ClusterCacheError> {
        let idx = *self
            .lease_to_domain
            .get(&lease)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        let region = self.resolve_native_region(idx, slot.region)?;
        let dom = &mut self.domains[idx];
        let native = *dom
            .leases
            .get(&lease)
            .ok_or(ClusterCacheError::UnknownLease(lease))?;
        let id = pages::SlotId::new(region, slot.index);
        let span = slot.span.ok_or(ClusterCacheError::Broken)?;
        let current = dom.dir.span(id).ok_or(ClusterCacheError::Broken)?;
        let kind = dom
            .dir
            .region_kind(region)
            .ok_or(ClusterCacheError::Broken)?;
        let cfg = dom
            .arenas
            .get(kind.0 as usize)
            .copied()
            .flatten()
            .ok_or(ClusterCacheError::Broken)?;
        if current.offset != span.offset
            || (cfg.aligned_payload && !span.len.is_multiple_of(cfg.align))
        {
            return Err(ClusterCacheError::Broken);
        }
        dom.dir.commit_span(native, id, span.generation, span.len)?;
        Ok(())
    }

    // ---- Host Frontier Group Directory API (Router-owned per domain) ----

    /// Registers a dedicated `HostLocal` or `HostPool` frontier arena in `domain`.
    /// Rejects `GpuWorkspace` and `Storage` tiers, and never attaches frontier
    /// regions to any common page LRU pool. Works cleanly even when regular host
    /// page slots are zero (host-only frontier cache).
    #[allow(clippy::too_many_arguments)]
    pub fn register_frontier_pool(
        &mut self,
        domain: &CacheDomain,
        node: NodeId,
        tier: CacheTier,
        groups: u32,
        group_bytes: u64,
        actual_bytes: u64,
        kinds: &[KindId],
    ) -> Result<(pages::FrontierPoolId, Vec<(KindId, RegionId)>), ClusterCacheError> {
        let route_tier = match tier {
            CacheTier::HostLocal => pages::FrontierRouteTier::HostLocal,
            CacheTier::HostPool => pages::FrontierRouteTier::HostPool,
            CacheTier::GpuWorkspace => pages::FrontierRouteTier::GpuWorkspace,
            CacheTier::Storage { priority } => pages::FrontierRouteTier::Storage { priority },
        };
        let resolved_tier = route_tier
            .try_into_frontier_tier()
            .map_err(|e| ClusterCacheError::Other(e.to_string()))?;
        let dom_idx = self.ensure_domain(domain);
        let mut native_regions = Vec::with_capacity(kinds.len());
        {
            let dom = &mut self.domains[dom_idx];
            for &kind in kinds {
                let rid = dom.add_region(kind, groups, false)?;
                native_regions.push((kind, rid));
            }
        }
        let spec = pages::FrontierPoolSpec {
            node: pages::FrontierNodeId(node.0),
            tier: route_tier,
            capacity_groups: groups,
            group_bytes,
            region_ids: native_regions.iter().map(|&(_, r)| r).collect(),
        };
        let pool_id = self.domains[dom_idx]
            .dir
            .register_frontier_pool(spec)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))?;
        let mut global_regions = Vec::with_capacity(native_regions.len());
        let mut snapshot_regions = Vec::new();
        let mut tail_regions = Vec::new();
        for (kind, native_rid) in native_regions {
            let global_rid = self.register_region_mapping(dom_idx, native_rid);
            global_regions.push((kind, global_rid));
            match domain.kinds.get(kind.0 as usize).map(|&(_, c)| c) {
                Some(Coverage::Handoff) => snapshot_regions.push((kind, global_rid)),
                Some(Coverage::EveryPage) => tail_regions.push((kind, global_rid)),
                _ => {}
            }
        }
        let dom = &mut self.domains[dom_idx];
        dom.frontier_pools.insert(
            pool_id,
            RouterFrontierPool {
                tier: resolved_tier,
                node,
                group_bytes,
                actual_bytes,
                groups,
                snapshot_regions,
                tail_regions,
            },
        );
        Ok((pool_id, global_regions))
    }

    /// Enables or disables new host frontier admissions/saves on `domain`
    /// (clean enablement/rollback control). Active transfer readers and
    /// in-flight same-request P/D handoffs drain normally.
    pub fn set_frontier_admissions_enabled(&mut self, domain: &CacheDomain, enabled: bool) {
        if let Some(&idx) = self.domain_index.get(domain) {
            self.domains[idx].frontier_admissions_enabled = enabled;
        }
    }

    /// Returns whether `domain` has any registered host frontier pools.
    pub fn has_frontier_pools(&self, domain: &CacheDomain) -> bool {
        self.domain_index.get(domain).is_some_and(|&idx| {
            let dom = &self.domains[idx];
            dom.frontier_admissions_enabled && !dom.frontier_pools.is_empty()
        })
    }

    pub(crate) fn can_reserve_capture(
        &self,
        lease: LeaseId,
        domain: &CacheDomain,
        point: pages::FrontierPoint,
    ) -> bool {
        self.lease_to_domain.get(&lease).is_some_and(|&idx| {
            let dom = &self.domains[idx];
            &dom.domain == domain
                && !self.lease_conflicted(lease)
                && !dom
                    .frontier_writers
                    .get(&lease)
                    .is_some_and(|writers| writers.iter().any(|(res, _)| res.point == point))
        })
    }

    pub(crate) fn track_capture(
        &mut self,
        lease: LeaseId,
        grant: pages::FrontierReservation,
    ) -> bool {
        let Some(&idx) = self.lease_to_domain.get(&lease) else {
            return false;
        };
        self.domains[idx]
            .frontier_writers
            .entry(lease)
            .or_default()
            .push((grant, false));
        true
    }

    /// Consume at most one fenced receipt for the exact grant, even if its
    /// publication still has to wait for the producer or for ordered seals.
    pub(crate) fn receive_capture(
        &mut self,
        lease: LeaseId,
        domain: &CacheDomain,
        grant: pages::FrontierReservation,
    ) -> bool {
        let Some(&idx) = self.lease_to_domain.get(&lease) else {
            return false;
        };
        let dom = &mut self.domains[idx];
        if &dom.domain != domain {
            return false;
        }
        let Some((_, received)) = dom
            .frontier_writers
            .get_mut(&lease)
            .and_then(|writers| writers.iter_mut().find(|(res, _)| *res == grant))
        else {
            return false;
        };
        !std::mem::replace(received, true)
    }

    /// A failed executor cannot publish a capture parked behind a seal or a
    /// handoff. Only a fenced grant can give its destination back. Other
    /// grants and independent checkpoint readers still protect the lease.
    pub(crate) fn retire_fenced_captures(&mut self, lease: LeaseId, read_done: bool) -> bool {
        let Some(&idx) = self.lease_to_domain.get(&lease) else {
            return false;
        };
        let dom = &mut self.domains[idx];
        let mut settled = read_done;
        let mut pending = false;
        if let Some(writers) = dom.frontier_writers.get(&lease) {
            for &(grant, received) in writers {
                if received {
                    let _ = dom.dir.abort_frontier_write(grant, true);
                    settled = true;
                } else {
                    pending = true;
                }
            }
        }
        settled
            && !pending
            && !dom.frontier_reads.contains_key(&lease)
            && !dom.sessions.get(&lease).is_some_and(|s| s.read.is_some())
    }

    /// Acquires one fresh outbound `Coverage::Handoff` private slot per handoff kind
    /// on `lease` for optional terminal output frontier capture. Returns `None` on
    /// backpressure or missing lease without failing the lease or blocking admission.
    pub fn alloc_frontier_src_state_slots(
        &mut self,
        domain: &CacheDomain,
        lease: LeaseId,
    ) -> Option<Vec<(KindId, SlotRef)>> {
        let &idx = self.domain_index.get(domain)?;
        let dom = &mut self.domains[idx];
        let &native = dom.leases.get(&lease)?;
        let handoff_kinds: Vec<KindId> = dom.domain.kinds_with(Coverage::Handoff).collect();
        if handoff_kinds.is_empty() {
            return Some(Vec::new());
        }
        // A terminal snapshot is expendable. Keep one inbound slot for
        // the next P/D continuation, even under concurrent output captures.
        let workspace = dom.dir.lease(native)?.workspace();
        if handoff_kinds
            .iter()
            .any(|kind| dom.dir.available(workspace, pages::KindId(kind.0)) <= 1)
        {
            dom.frontier_obs
                .record_skip(keel_scheduling::metrics::FrontierSaveSkipReason::Backpressure);
            return None;
        }
        // Handoff slots of the same kind may still be sources for an
        // asynchronous prompt capture. Partial grants stay with the lease.
        let mut slots = Vec::with_capacity(handoff_kinds.len());
        for kind in handoff_kinds {
            if dom
                .dir
                .alloc_private(native, pages::KindId(kind.0), 1)
                .is_err()
            {
                dom.frontier_obs
                    .record_skip(keel_scheduling::metrics::FrontierSaveSkipReason::Backpressure);
                return None;
            }
            let slot_id = *dom.dir.lease(native)?.private().last()?;
            let global_region = dom.regions.get(slot_id.region())?;
            slots.push((
                kind,
                SlotRef {
                    region: global_region,
                    index: slot_id.index(),
                    span: None,
                },
            ));
        }
        Some(slots)
    }

    /// Reserves one host Frontier Group slot in `domain` (`ReserveFrontier`).
    pub fn reserve_frontier(
        &mut self,
        domain: &CacheDomain,
        req: pages::ReserveFrontierReq,
    ) -> Result<(pages::ReserveFrontierOutcome, Option<FrontierDestination>), ClusterCacheError>
    {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        let dom = &mut self.domains[idx];
        if !dom.frontier_admissions_enabled {
            dom.frontier_obs
                .record_skip(keel_scheduling::metrics::FrontierSaveSkipReason::Disabled);
            return Ok((
                pages::ReserveFrontierOutcome::Skipped(pages::SkipReason::NoPoolAvailable),
                None,
            ));
        }
        let outcome = dom
            .dir
            .reserve_frontier(req)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))?;
        match outcome {
            pages::ReserveFrontierOutcome::Reserved(res) => {
                // Immediately mark Writing as the node is about to execute the host transfer.
                let _ = dom.dir.mark_frontier_writing(res);
                let target = dom.frontier_pools.get(&res.alloc.pool).map(|p| {
                    let mut regions =
                        Vec::with_capacity(p.snapshot_regions.len() + p.tail_regions.len());
                    regions.extend_from_slice(&p.snapshot_regions);
                    regions.extend_from_slice(&p.tail_regions);
                    (p.node, p.group_bytes, regions)
                });
                Ok((outcome, target))
            }
            pages::ReserveFrontierOutcome::Skipped(reason) => {
                match reason {
                    pages::SkipReason::NoPoolAvailable => {
                        dom.frontier_obs.record_skip(
                            keel_scheduling::metrics::FrontierSaveSkipReason::Disabled,
                        );
                    }
                    pages::SkipReason::CapacityExhausted => {
                        dom.frontier_obs.record_skip(
                            keel_scheduling::metrics::FrontierSaveSkipReason::CapacityExhausted,
                        );
                    }
                }
                Ok((outcome, None))
            }
        }
    }

    /// Commits a written host Frontier Group (`FrontierWritten`) after joining
    /// with confirmed physical seal progress on `lease` (if present). Never
    /// exposes a frontier past an unconfirmed seal or canonical conflict.
    pub fn commit_frontier(
        &mut self,
        domain: &CacheDomain,
        lease: Option<LeaseId>,
        reservation: pages::FrontierReservation,
        mut commit: pages::FrontierCommit,
        required_sealed_depth: u32,
    ) -> Result<pages::CommitOutcome, ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        let dom = &mut self.domains[idx];
        if let Some(lease_id) = lease {
            let verified = dom.leases.get(&lease_id).is_some_and(|&native| {
                commit.page_tokens == domain.page_tokens
                    && dom
                        .dir
                        .frontier_matches_lease(native, &commit, required_sealed_depth)
            });
            if !verified {
                let _ = dom
                    .dir
                    .abort_frontier_write(reservation, commit.writer_fenced);
                dom.frontier_obs.record_skip(
                    keel_scheduling::metrics::FrontierSaveSkipReason::CanonicalConflict,
                );
                return Err(ClusterCacheError::Other(
                    "frontier does not match the confirmed lease path".into(),
                ));
            }
        }
        // Resolve `incarnation == 0` placeholders from live canonical pages in the
        // directory (explicit non-zero incarnations remain strictly validated verbatim).
        let resolve = |a: &mut pages::FrontierAnchor| -> bool {
            if let pages::FrontierAnchor::Page { key, incarnation } = a
                && *incarnation == 0
            {
                if let Some(live_inc) = dom.dir.page_incarnation(*key) {
                    *incarnation = live_inc;
                } else {
                    return false;
                }
            }
            true
        };
        let ok_primary = resolve(&mut commit.primary_anchor);
        let ok_indexed = commit.indexed_anchors.iter_mut().all(resolve);
        if !ok_primary || !ok_indexed {
            let _ = dom
                .dir
                .abort_frontier_write(reservation, commit.writer_fenced);
            dom.frontier_obs
                .record_skip(keel_scheduling::metrics::FrontierSaveSkipReason::CanonicalConflict);
            return Err(ClusterCacheError::Other(
                "required frontier anchor page is missing from directory".into(),
            ));
        }
        let payload = commit.payload_bytes;
        let outcome = dom
            .dir
            .commit_frontier(reservation, commit)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))?;
        dom.frontier_obs.transferred_payload_bytes = dom
            .frontier_obs
            .transferred_payload_bytes
            .saturating_add(payload);
        Ok(outcome)
    }

    /// Aborts an in-flight host frontier write on `domain`.
    pub fn abort_frontier_write(
        &mut self,
        domain: &CacheDomain,
        reservation: pages::FrontierReservation,
        writer_fenced: bool,
    ) -> Result<(), ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        self.domains[idx]
            .dir
            .abort_frontier_write(reservation, writer_fenced)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))
    }

    /// Completes the writer fence for an aborted or invalidated frontier write.
    pub fn finish_frontier_writer_fence(
        &mut self,
        domain: &CacheDomain,
        reservation: pages::FrontierReservation,
    ) -> Result<(), ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        self.domains[idx]
            .dir
            .finish_frontier_writer_fence(reservation)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))
    }

    pub(crate) fn spill_frontier(
        &mut self,
        domain: &CacheDomain,
        pool: pages::FrontierPoolId,
        cluster: &ClusterState,
    ) -> Option<MigrationBatch> {
        let idx = *self.domain_index.get(domain)?;
        let dom = &mut self.domains[idx];
        let grant = dom.dir.frontiers_mut().begin_spill(pool)?;
        let exec_node = NodeId(grant.src.node.0);
        let copies = (|| {
            let src = dom.frontier_pools.get(&grant.src.pool)?;
            let dst = dom.frontier_pools.get(&grant.dst.pool)?;
            let parts = keel_scheduling::kv::frontier_move_parts(
                dom.dir.frontiers().get(grant.group)?,
                (&src.snapshot_regions, &src.tail_regions),
                (&dst.snapshot_regions, &dst.tail_regions),
            )?;
            parts
                .into_iter()
                .map(|(kind, anchor, from, to)| {
                    cluster.can_transfer(from, to).then_some(SlotCopy {
                        kind,
                        anchor,
                        src_node: exec_node,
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
                })
                .collect::<Option<Vec<_>>>()
        })();
        let Some(copies) = copies else {
            let _ = dom.dir.abort_frontier_move(grant.move_id, true, true);
            return None;
        };
        let ticket = TicketId(self.alloc_id());
        self.frontier_moves
            .insert(ticket, (idx, exec_node, grant.move_id));
        Some(MigrationBatch {
            ticket,
            exec_node,
            copies,
        })
    }

    /// Starts an atomic `HostLocal <-> HostPool` move for a host frontier group.
    pub fn begin_frontier_move(
        &mut self,
        domain: &CacheDomain,
        group: pages::FrontierGroupId,
        dst_tier: pages::FrontierRouteTier,
        preferred_dst_node: Option<NodeId>,
    ) -> Result<pages::FrontierMoveGrant, ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        self.domains[idx]
            .dir
            .begin_frontier_move(
                group,
                dst_tier,
                preferred_dst_node.map(|n| pages::FrontierNodeId(n.0)),
            )
            .map_err(|e| ClusterCacheError::Other(e.to_string()))
    }

    /// Commits a host frontier tier move atomically.
    pub fn commit_frontier_move(
        &mut self,
        domain: &CacheDomain,
        move_id: pages::FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        self.domains[idx]
            .dir
            .commit_frontier_move(move_id, src_read_fenced, dst_write_fenced)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))
    }

    /// Aborts a host frontier tier move, keeping the source reserved until fenced.
    pub fn abort_frontier_move(
        &mut self,
        domain: &CacheDomain,
        move_id: pages::FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        self.domains[idx]
            .dir
            .abort_frontier_move(move_id, src_read_fenced, dst_write_fenced)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))
    }

    /// Finishes delayed move fences for an already-aborted move.
    pub fn finish_frontier_move_fences(
        &mut self,
        domain: &CacheDomain,
        move_id: pages::FrontierMoveId,
        src_read_fenced: bool,
        dst_write_fenced: bool,
    ) -> Result<(), ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        self.domains[idx]
            .dir
            .finish_frontier_move_fences(move_id, src_read_fenced, dst_write_fenced)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))
    }

    /// Invalidates all host frontier pools & groups hosted on `node` across every
    /// cache domain (quarantining allocations until fenced).
    pub fn invalidate_frontier_node(
        &mut self,
        node: NodeId,
        quarantine_until_fenced: bool,
    ) -> usize {
        let mut total = 0;
        let fnode = pages::FrontierNodeId(node.0);
        for dom in &mut self.domains {
            total += dom
                .dir
                .invalidate_frontier_node(fnode, quarantine_until_fenced);
            dom.frontier_pools.retain(|_, p| p.node != node);
        }
        total
    }

    /// Invalidates one host frontier group on `domain`.
    pub fn invalidate_frontier_group(
        &mut self,
        domain: &CacheDomain,
        group: pages::FrontierGroupId,
        quarantine_slot: bool,
    ) -> Result<(), ClusterCacheError> {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Err(ClusterCacheError::UnknownDomain);
        };
        self.domains[idx]
            .dir
            .invalidate_frontier_group(group, quarantine_slot)
            .map_err(|e| ClusterCacheError::Other(e.to_string()))
    }

    /// Reports completion or failure of an optional frontier/tail read attached
    /// to `lease`. Unpins the frontier group (and any sealed-page fork pin),
    /// recording executed frontier hits ONLY when `ok == true` (never reporting
    /// a projected hit as an executed hit).
    pub fn complete_frontier_read(&mut self, lease: LeaseId, ok: bool, payload_bytes: u64) -> bool {
        let Some(&idx) = self.lease_to_domain.get(&lease) else {
            return false;
        };
        let dom = &mut self.domains[idx];
        let Some(fr) = dom.frontier_reads.remove(&lease) else {
            return false;
        };
        if ok && !fr.reported {
            dom.dir.frontiers_mut().note_restore(fr.read_pin);
        }
        let _ = dom.dir.unpin_frontier_read(fr.read_pin);
        if let Some(fork_pin) = fr.fork_page_pin {
            let _ = dom.dir.unpin_prefix(fork_pin);
        }
        if !fr.reported {
            if ok {
                dom.frontier_obs
                    .record_executed_restore(&fr.plan, fr.matched_pages, Some(fr.tier));
                dom.frontier_obs.transferred_payload_bytes = dom
                    .frontier_obs
                    .transferred_payload_bytes
                    .saturating_add(payload_bytes);
            } else {
                dom.frontier_obs.optional_load_failures_recovered = dom
                    .frontier_obs
                    .optional_load_failures_recovered
                    .saturating_add(1);
            }
        }
        true
    }

    /// Records an executed restore plan that did not use an optional frontier
    /// (e.g., full-page-only hit or cold prompt) for accurate replay & full-page
    /// hit accounting.
    pub fn record_plain_restore(&mut self, domain: &CacheDomain, plan: &RestorePlan, matched: u32) {
        if let Some(&idx) = self.domain_index.get(domain) {
            self.domains[idx]
                .frontier_obs
                .record_executed_restore(plan, matched, None);
        }
    }

    /// Records a skipped optional frontier save reason on `domain`.
    pub fn record_frontier_skip(
        &mut self,
        domain: &CacheDomain,
        reason: keel_scheduling::metrics::FrontierSaveSkipReason,
    ) {
        if let Some(&idx) = self.domain_index.get(domain) {
            self.domains[idx].frontier_obs.record_skip(reason);
        }
    }

    /// Returns aggregated frontier observability metrics across all domains.
    pub fn frontier_metrics(&self) -> keel_scheduling::metrics::FrontierObservabilityMetrics {
        let mut total = keel_scheduling::metrics::FrontierObservabilityMetrics::default();
        for dom in &self.domains {
            total.merge_from(&dom.frontier_metrics());
        }
        total
    }

    /// Returns frontier observability metrics for a single domain.
    pub fn domain_frontier_metrics(
        &self,
        domain: &CacheDomain,
    ) -> keel_scheduling::metrics::FrontierObservabilityMetrics {
        let Some(&idx) = self.domain_index.get(domain) else {
            return Default::default();
        };
        self.domains[idx].frontier_metrics()
    }

    /// Evaluates host FrontierDirectory candidates, pins the winning frontier
    /// group (and any older sealed page for `SealedPageClone` without inserting
    /// its key into the new page table), and populates `grant.optional_frontier_loads`.
    fn prepare_host_frontier_session(
        &mut self,
        cluster: &ClusterState,
        rep: &ReplicaState,
        job: &PreprocessedJob,
        scope: u128,
        grant: &mut AdmitResult,
    ) -> Option<RestorePlan> {
        let matches =
            self.evaluate_host_frontiers(cluster, rep, job, scope, grant.matched_pages)?;
        if matches.is_empty() {
            return None;
        }
        let policy = RestorePolicy::from_caps(&rep.capabilities);
        let protected_end = u64::from(grant.matched_pages) * u64::from(rep.domain.page_tokens);
        let spans: Vec<(u32, u32)> = job
            .media_spans
            .iter()
            .map(|m| (m.start_token, m.end_token))
            .collect();
        let (plan, selected) = keel_scheduling::kv::select_best_frontier_restore(
            &policy,
            job.tokens.len() as u64,
            protected_end,
            &spans,
            &matches,
        );
        let chosen = selected?;
        let min_frontier = u64::from(self.min_frontier_branch_tokens);
        if min_frontier > 0 && plan.cursor < min_frontier {
            return None;
        }
        let idx = *self.lease_to_domain.get(&grant.lease)?;
        let (read_pin, fgrant) = self.domains[idx]
            .dir
            .pin_frontier_read(chosen.group_id)
            .ok()?;

        let mut fork_pin: Option<pages::PinId> = None;
        let copies = (|| -> Option<Vec<SlotCopy>> {
            let dom = &mut self.domains[idx];
            let pool_meta = dom.frontier_pools.get(&fgrant.alloc.pool)?;
            let src_node = pool_meta.node;
            let snapshot_regions = pool_meta.snapshot_regions.clone();
            let tail_regions = pool_meta.tail_regions.clone();
            let mut out = Vec::new();

            // 1. Snapshot copies (Handoff kinds) -> lease's private handoff slots.
            for (kind, src_region) in snapshot_regions {
                let dst = grant
                    .private_slots
                    .iter()
                    .find(|&&(k, _)| k == kind)
                    .map(|&(_, s)| s)?;
                if !cluster.can_transfer(src_region, dst.region) {
                    return None;
                }
                out.push(SlotCopy {
                    anchor: LogicalAnchor::State {
                        position: fgrant.position,
                    },
                    kind,
                    src_node,
                    src: SlotRef {
                        region: src_region,
                        index: fgrant.alloc.slot,
                        span: None,
                    },
                    dst,
                });
            }

            // 2. Partial-page tail copies (FrontierPrivateTail or SealedPageClone).
            if let Some(tc) = plan.tail_copies.first() {
                match tc.source {
                    TailCopySource::FrontierPrivateTail { .. } => {
                        for (kind, src_region) in tail_regions {
                            let dst = grant
                                .page_tables
                                .iter()
                                .find(|(k, _)| *k == kind)
                                .and_then(|(_, tbl)| tbl.get(tc.page_index as usize).copied())?;
                            if !cluster.can_transfer(src_region, dst.region) {
                                return None;
                            }
                            out.push(SlotCopy {
                                anchor: LogicalAnchor::Tail {
                                    index: tc.page_index,
                                    valid_tokens: tc.valid_tokens,
                                },
                                kind,
                                src_node,
                                src: SlotRef {
                                    region: src_region,
                                    index: fgrant.alloc.slot,
                                    span: None,
                                },
                                dst,
                            });
                        }
                    }
                    TailCopySource::SealedPageClone {
                        source_page_key,
                        source_incarnation,
                    } => {
                        // Pin the older branch's sealed full page WITHOUT inserting its
                        // full-page key into the new lease's page table as a shared page.
                        let page_copies =
                            dom.dir.page_copies(source_page_key, source_incarnation)?;
                        let mut selected = Vec::new();
                        for kind in dom.domain.kinds_with(Coverage::EveryPage) {
                            let pk = pages::KindId(kind.0);
                            let dst = grant
                                .page_tables
                                .iter()
                                .find(|(k, _)| *k == kind)
                                .and_then(|(_, tbl)| tbl.get(tc.page_index as usize).copied())?;
                            // Select a reachable physical replica of the sealed full page.
                            let (src_slot, native_src) =
                                page_copies.iter().find_map(|&(k, s)| {
                                    if k != pk {
                                        return None;
                                    }
                                    let global_r = dom.regions.get(s.region())?;
                                    if !cluster.can_transfer(global_r, dst.region) {
                                        return None;
                                    }
                                    let slot_ref = SlotRef {
                                        region: global_r,
                                        index: s.index(),
                                        span: dom.dir.span(s),
                                    };
                                    (slot_ref != dst).then_some((slot_ref, s))
                                })?;
                            selected.push(native_src);
                            let page_src_node = cluster.region(src_slot.region)?.node;
                            out.push(SlotCopy {
                                anchor: LogicalAnchor::Tail {
                                    index: tc.page_index,
                                    valid_tokens: tc.valid_tokens,
                                },
                                kind,
                                src_node: page_src_node,
                                src: src_slot,
                                dst,
                            });
                        }
                        let (pin, _) = dom
                            .dir
                            .pin_page_for_fork_where(
                                source_page_key,
                                source_incarnation,
                                |_, slot| selected.contains(&slot),
                            )
                            .ok()?;
                        fork_pin = Some(pin);
                    }
                }
            }
            Some(out)
        })();

        let Some(copies) = copies else {
            let dom = &mut self.domains[idx];
            let _ = dom.dir.unpin_frontier_read(read_pin);
            if let Some(pin) = fork_pin {
                let _ = dom.dir.unpin_prefix(pin);
            }
            return None;
        };

        let dom = &mut self.domains[idx];
        dom.checkpoint_grants = dom.checkpoint_grants.saturating_add(1);
        dom.frontier_reads.insert(
            grant.lease,
            FrontierLeaseRead {
                read_pin,
                fork_page_pin: fork_pin,
                tier: chosen.tier,
                plan: plan.clone(),
                matched_pages: grant.matched_pages,
                reported: false,
            },
        );
        grant.optional_frontier_loads = copies;
        grant.optional_frontier_tier = Some(chosen.tier);
        Some(plan)
    }
}
