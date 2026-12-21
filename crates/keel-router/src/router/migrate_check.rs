//! Validate cross-component ownership after all images have been installed.
//! Keep this pass read-only. In particular, a receipt missing at the cut may
//! still arrive through a participant's successor lane.
use super::*;
use crate::PinId;

#[derive(Default)]
struct Reservations {
    active: u32,
    reserved: u32,
    tokens: u64,
    producers: usize,
}

#[derive(Default)]
struct Owners {
    leases: HashMap<LeaseId, ReqId>,
    loads: HashMap<TicketId, (NodeId, ReqId, LeaseId)>,
    pins: HashSet<PinId>,
    staging: HashMap<(NodeId, CacheDomain), HashSet<u32>>,
    seats: HashMap<ReplicaId, Reservations>,
    accounts: HashSet<ReqId>,
}

fn replica(cluster: &ClusterState, node: NodeId, id: ReplicaId) -> Result<&ReplicaState, String> {
    cluster
        .replica(id)
        .filter(|rep| rep.node_id == node && cluster.node(node).is_some())
        .ok_or_else(|| "request references a missing or mismatched replica".into())
}

impl Owners {
    fn account(
        &mut self,
        accounting: &Accounting,
        id: ReqId,
        job: Option<&PreprocessedJob>,
        dispatched: bool,
    ) -> Result<(), String> {
        if !self.accounts.insert(id) || !accounting.migration_account(id, job, dispatched)? {
            return Err("missing or duplicate request account".into());
        }
        Ok(())
    }

    fn pin(
        &mut self,
        cache: &ClusterCache,
        pin: PinId,
        domain: Option<&CacheDomain>,
    ) -> Result<(), String> {
        if !self.pins.insert(pin)
            || cache
                .migration_pin_domain(pin)
                .is_none_or(|d| domain.is_some_and(|expected| d != expected))
        {
            return Err("missing, duplicate or mismatched queue pin".into());
        }
        Ok(())
    }

    fn workspace(
        &mut self,
        cache: &ClusterCache,
        id: ReqId,
        rep: &ReplicaState,
        lease: LeaseId,
        load: Option<TicketId>,
    ) -> Result<(), String> {
        if self.leases.insert(lease, id).is_some()
            || cache.migration_grant(lease) != Some((rep.workspace_pool, load))
            || load.is_some_and(|t| self.loads.insert(t, (rep.node_id, id, lease)).is_some())
        {
            return Err("lease or load does not belong to a unique workspace owner".into());
        }
        Ok(())
    }

    fn staging(
        &mut self,
        cluster: &ClusterState,
        node: NodeId,
        grant: &StagingGrant,
    ) -> Result<(), String> {
        if grant.node_id != node
            || !self
                .staging
                .entry((node, grant.domain.clone()))
                .or_default()
                .insert(grant.slot_index)
            || !cluster.migration_staging_grant(grant)
        {
            return Err("invalid or multiply owned handoff staging slot".into());
        }
        Ok(())
    }

    fn source<P: RouterPolicy>(
        &mut self,
        r: &Router<P>,
        id: ReqId,
        source: &PullSource,
        retiring: bool,
    ) -> Result<(), String> {
        match source {
            PullSource::Workspace(node, rid, lease, owner) => {
                if *owner != id {
                    return Err("mismatched handoff source request".into());
                }
                if retiring && r.cluster.replica(*rid).is_none() {
                    return self.withdrawn(r, id, *node, *lease);
                }
                let rep = replica(&r.cluster, *node, *rid)?;
                self.workspace(&r.cache, id, rep, *lease, None)
            }
            PullSource::Staging(node, grant) => self.staging(&r.cluster, *node, grant),
        }
    }

    // A surviving peer can still be draining a transfer into or out of a
    // failed workspace. Only a broken, unmapped lease may lack a live replica.
    fn withdrawn<P: RouterPolicy>(
        &mut self,
        r: &Router<P>,
        id: ReqId,
        node: NodeId,
        lease: LeaseId,
    ) -> Result<(), String> {
        if !r
            .cluster
            .node(node)
            .is_some_and(|n| n.lifecycle == NodeLifecycle::Failed)
            || !r.cache.migration_withdrawn_lease(lease)
            || self.leases.insert(lease, id).is_some()
        {
            return Err("unproven retired workspace".into());
        }
        Ok(())
    }

    fn allocation<P: RouterPolicy>(
        &mut self,
        r: &Router<P>,
        id: ReqId,
        a: &Allocation,
        job: Option<&PreprocessedJob>,
    ) -> Result<(), String> {
        if matches!(a.charge, Charge::Released)
            && job.is_none()
            && a.load.is_none()
            && r.cluster.replica(a.replica).is_none()
            && matches!(r.active.get(&id), Some(RequestState::Cancelling(_)))
        {
            return self.withdrawn(r, id, a.node, a.lease);
        }
        let rep = replica(&r.cluster, a.node, a.replica)?;
        self.workspace(&r.cache, id, rep, a.lease, a.load)?;
        if job.is_some_and(|job| !job.compatible(rep) || job.tier != a.tier)
            || a.charged_prefill_pages.is_some() != rep.prefill_work.contains_key(&a.lease)
            || (a.charged_prefill_pages.is_some() && !rep.role.can_prefill())
        {
            return Err("allocation does not match replica or prompt work".into());
        }
        let seats = self.seats.entry(a.replica).or_default();
        seats.producers += usize::from(a.charged_prefill_pages.is_some());
        match a.charge {
            Charge::Released => return Ok(()),
            Charge::Prefill if rep.role.can_prefill() => seats.active += 1,
            Charge::Generating(_) if rep.role.can_decode() => seats.active += 1,
            Charge::Reserved(tokens) | Charge::Pulling(tokens) if rep.role.can_decode() => {
                if matches!(a.charge, Charge::Reserved(_)) {
                    seats.reserved += 1;
                } else {
                    seats.active += 1;
                }
                seats.tokens = seats
                    .tokens
                    .checked_add(tokens)
                    .ok_or("reservation overflow")?;
            }
            _ => return Err("allocation conflicts with the replica role".into()),
        }
        Ok(())
    }

    fn replicas<P: RouterPolicy>(&mut self, r: &Router<P>) -> Result<(), String> {
        let mut slots = HashSet::new();
        let mut pools = HashSet::new();
        for rep in r.cluster.all_replicas() {
            let resource = r.resources.get(&rep.id).ok_or("missing replica resource")?;
            if !pools.insert(rep.workspace_pool)
                || !r.cache.migration_workspace(rep)
                || rep.load.replica_id != rep.id
                || rep.load.replica_epoch != rep.replica_epoch
                || !matches!(rep.health_state, crate::wire::ReplicaHealthState::Online {epoch} if epoch == rep.replica_epoch)
                || resource.applied_role_changes != rep.role_generation
                || resource.locked != (resource.role_locked && resource.tier_locked)
                || resource.tier_slot.is_some() != resource.base_tier.is_some()
                || (rep.role.can_decode() && rep.tier.is_none())
            {
                return Err("replica identity, role or workspace mismatch".into());
            }
            if let (Some(tier), Some(slot)) = (&resource.base_tier, resource.tier_slot) {
                let key = (rep.model_id().to_owned(), tier.clone());
                if r.next_tier_slot.get(&key).is_none_or(|&next| slot >= next)
                    || !slots.insert((key, slot))
                {
                    return Err("invalid replica tier slot".into());
                }
            }
            // Active KV is a heartbeat sample. Only router-owned counters
            // admit an exact comparison with the captured allocations.
            let seats = self.seats.remove(&rep.id).unwrap_or_default();
            if seats.active != rep.load.active_seqs
                || seats.reserved != rep.reserved_seqs
                || seats.tokens != rep.reserved_kv_tokens
                || seats.producers != rep.prefill_work.len()
            {
                return Err("replica reservations differ from live allocations".into());
            }
        }
        if !self.seats.is_empty() || pools.len() != r.resources.len() {
            return Err("orphan replica resource".into());
        }
        Ok(())
    }
}

impl<P: RouterPolicy> Router<P> {
    pub(super) fn validate_migrated_graph(&self) -> Result<(), String> {
        let mut owners = Owners::default();
        for e in self.prefill_queue.iter_fifo() {
            let id = e.job.req_id;
            if let Some(pin) = e.pin {
                owners.pin(&self.cache, pin, e.job.cache_domain.as_ref())?;
            }
            // The first attempt has no account until it acquires a lease.
            // A retry retains the account and credit of its previous attempt.
            if self.accounting.migration_account(id, Some(&e.job), false)? {
                owners.accounts.insert(id);
            }
        }
        for (&id, placement) in &self.vision {
            let rep = replica(&self.cluster, placement.node, placement.replica)?;
            if self
                .prefill_queue
                .get(id)
                .is_none_or(|e| e.job.model_id != rep.model_id())
            {
                return Err("vision placement has no matching queued job".into());
            }
        }
        for tier in self.decode_queue.tiers() {
            for e in self.decode_queue.iter_tier(tier) {
                let id = e.job.req_id;
                let h = &e.handoff;
                let rep = replica(&self.cluster, h.prefill_node, h.prefill_replica)?;
                owners.account(&self.accounting, id, Some(&e.job), true)?;
                let staged = e.location == HandoffLocation::OffloadedToHost;
                if h.req_id != id
                    || !e.job.compatible(rep)
                    || e.pin.is_some() != (staged && h.sealed_pages != 0)
                    || e.staging_grant.is_some() != (e.location != HandoffLocation::OnPrefillGpu)
                {
                    return Err("queued handoff does not match producer".into());
                }
                if !staged {
                    owners.workspace(&self.cache, id, rep, h.prefill_lease, None)?;
                }
                if let Some(grant) = &e.staging_grant {
                    owners.staging(&self.cluster, h.prefill_node, grant)?;
                    if grant.domain != rep.domain
                        || (staged
                            && (h.tail_pages != grant.tail_slots
                                || h.state_slots != grant.state_slots))
                    {
                        return Err("queued handoff staging mismatch".into());
                    }
                }
                if let Some(pin) = e.pin {
                    owners.pin(&self.cache, pin, Some(&rep.domain))?;
                }
            }
        }
        for (&id, state) in &self.active {
            let dispatched = !self.prefill_queue.waits.contains(id);
            match state {
                RequestState::Prefill(p) => {
                    owners.allocation(self, id, &p.p, Some(&p.job))?;
                    if p.binding.as_ref().is_none_or(|b| b.d.is_some()) {
                        owners.account(&self.accounting, id, Some(&p.job), dispatched)?;
                    }
                    if let Some(b) = &p.binding {
                        if b.producer.as_ref().is_some_and(|m| {
                            m.req_id != id
                                || m.prefill_lease != p.p.lease
                                || m.decode_lease != b.lease
                        }) || b
                            .finish
                            .as_ref()
                            .is_some_and(|m| m.req_id != id || m.lease != b.lease)
                            || b.seal_ranges
                                .iter()
                                .any(|m| m.req_id != id || m.lease != b.lease)
                            || b.frontier_writes
                                .iter()
                                .any(|m| m.req_id != id || m.lease != b.lease)
                        {
                            return Err("early decode receipt does not match binding".into());
                        }
                        if let Some(d) = &b.d {
                            owners.allocation(self, id, d, Some(&p.job))?;
                        }
                    }
                }
                RequestState::Generation(g) => {
                    let job = g.pending_job.as_deref();
                    owners.account(&self.accounting, id, job, dispatched)?;
                    owners.allocation(self, id, &g.d, job)?;
                    if dispatched == job.is_some()
                        || g.frontier_writes
                            .iter()
                            .any(|m| m.req_id != id || m.lease != g.d.lease)
                    {
                        return Err("inconsistent generation dispatch or receipt".into());
                    }
                    if let Some(source) = &g.source {
                        owners.source(self, id, source, false)?;
                    }
                }
                RequestState::Cancelling(fence) => match fence {
                    Fence::Single(a) => owners.allocation(self, id, a, None)?,
                    Fence::Push { p, d, .. } => {
                        owners.allocation(self, id, p, None)?;
                        owners.allocation(self, id, d, None)?;
                    }
                    Fence::Pull { d, source } => {
                        owners.allocation(self, id, d, None)?;
                        owners.source(self, id, source, true)?;
                    }
                    Fence::Offload {
                        node,
                        replica: rid,
                        lease,
                        grant,
                        ..
                    } => {
                        let rep = replica(&self.cluster, *node, *rid)?;
                        owners.workspace(&self.cache, id, rep, *lease, None)?;
                        owners.staging(&self.cluster, *node, grant)?;
                    }
                },
            }
        }
        // A retiring decoder and its queued retry can share the logical ID.
        for (&id, a) in &self.retiring {
            owners.allocation(self, id, a, None)?;
        }
        for (id, source) in self.io_fences.migration_sources() {
            owners.source(self, *id, source, true)?;
        }
        let mut deferred = HashMap::new();
        for (lease, id) in self.io_fences.migration_holds() {
            if deferred.insert(lease, id).is_some_and(|other| other != id)
                || owners.leases.contains_key(&lease)
                || self.cache.lease_depth(lease).is_none()
            {
                return Err("invalid deferred lease ownership".into());
            }
        }
        owners.leases.extend(deferred);
        self.cluster.validate_staging_owners(&owners.staging)?;
        self.io_fences
            .validate_migration_io(&owners.leases, &owners.loads)?;
        if owners.leases.len() != self.cache.live_lease_count()
            || owners.pins.len() != self.cache.migration_pin_count()
            || owners.accounts.len() != self.accounting.migration_count()
        {
            return Err("orphan lease, queue pin or account".into());
        }
        owners.replicas(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::default_policy;
    use crate::router::handoff_tests::{bound, finish, fixtures, pulling, register};

    #[test]
    fn reconciles_early_reservations_and_parked_terminal_leases() {
        let (mut r, sent, decoder) = bound();
        r.validate_migrated_graph().unwrap();
        r.cluster.replica_mut(decoder).unwrap().reserved_kv_tokens += 1;
        assert!(r.validate_migrated_graph().is_err());
        r.cluster.replica_mut(decoder).unwrap().reserved_kv_tokens -= 1;
        r.on_finish_lease(finish(sent.decode_lease));
        r.validate_migrated_graph().unwrap();
        assert_eq!(r.cluster.replica(decoder).unwrap().reserved_seqs, 0);
        r.resources.get_mut(&decoder).unwrap().applied_role_changes += 1;
        assert!(r.validate_migrated_graph().is_err());
    }

    #[test]
    fn retiring_decoder_may_share_request_id_with_a_queued_retry() {
        let (mut r, mut sent, _) = bound();
        sent.ok = false;
        sent.error = Some(format!("{}timeout", crate::wire::HANDOFF_IMPORT_FAILED));
        r.on_prefill_handoff_sent(sent.clone());
        assert!(r.prefill_queue.get(sent.req_id).is_some());
        r.validate_migrated_graph().unwrap();
        r.retiring.get_mut(&sent.req_id).unwrap().node = NodeId(u32::MAX);
        assert!(r.validate_migrated_graph().is_err());
    }

    #[test]
    fn pending_dispatch_and_cancellation_have_different_billing_owners() {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        register(&mut r, "hybrid", ReplicaRole::Hybrid);
        let id = ReqId(8);
        assert!(
            r.submit_job(fixtures::make_job(id.0, "model", vec![1; 17], vec![17]))
                .accepted
        );
        r.validate_migrated_graph().unwrap();
        r.step();
        r.validate_migrated_graph().unwrap();
        assert!(matches!(
            r.take_actions().as_slice(),
            [RouterAction::RunPrefill { .. }]
        ));
        r.validate_migrated_graph().unwrap();
        let ledger = std::mem::take(&mut r.accounting);
        assert!(r.validate_migrated_graph().is_err());
        r.accounting = ledger;
        r.cancel_job(id);
        assert!(matches!(
            r.active.get(&id),
            Some(RequestState::Cancelling(_))
        ));
        r.validate_migrated_graph().unwrap();
    }

    #[test]
    fn rejects_aliased_pull_sources_even_after_client_cancellation() {
        let (mut r, _, lease, d) = pulling();
        let id = d.job.req_id;
        r.validate_migrated_graph().unwrap();
        r.cancel_job(id);
        r.validate_migrated_graph().unwrap();
        let Some(RequestState::Cancelling(Fence::Pull {
            source: PullSource::Workspace(_, _, src, _),
            ..
        })) = r.active.get_mut(&id)
        else {
            panic!()
        };
        assert_eq!(*src, lease);
        *src = d.lease;
        assert!(r.validate_migrated_graph().is_err());
    }

    #[test]
    fn discarded_workspace_survives_only_as_a_broken_fenced_source() {
        let (mut r, p, lease, d) = pulling();
        let node = r.cluster.replica(p).unwrap().node_id;
        r.on_node_down(node);
        assert!(matches!(
            r.active.get(&d.job.req_id),
            Some(RequestState::Cancelling(Fence::Pull { .. }))
        ));
        assert!(r.cache.migration_withdrawn_lease(lease));
        r.validate_migrated_graph().unwrap();
        let now = Instant::now();
        let cache = r.cache.migration_export(now).unwrap();
        r.cache.migration_import(&cache, now).unwrap();
        r.validate_migrated_graph().unwrap();
        r.on_finish_lease(finish(d.lease));
        r.validate_migrated_graph().unwrap();
        assert_eq!(r.cache.live_lease_count(), 0);
    }

    #[test]
    fn rejects_a_locally_valid_work_image_with_an_unrelated_cache() {
        let (mut r, sent, _) = bound();
        let now = Instant::now();
        let work = r.export_work(now).unwrap();
        let cache = r.cache.migration_export(now).unwrap();
        r.import_work(&work, now).unwrap();
        r.cache.migration_import(&cache, now).unwrap();
        r.validate_migrated_graph().unwrap();
        r.cache.release(sent.prefill_lease).unwrap();
        assert!(r.validate_migrated_graph().is_err());
    }

    fn queued_handoff() -> (
        Router<crate::policy::defaults::DefaultRouterPolicy>,
        PrefillHandoffSentMsg,
        ReplicaId,
    ) {
        let (mut r, sent, d) = bound();
        let Some(RequestState::Prefill(p)) = r.active.get(&sent.req_id) else {
            panic!()
        };
        let producer = p.p.replica;
        let node = p.p.node;
        r.on_frontier_producer(
            node,
            crate::wire::FrontierProducer::Done(PrefillDoneMsg {
                handoff: crate::HandoffDesc {
                    req_id: sent.req_id,
                    prefill_node: p.p.node,
                    prefill_replica: producer,
                    prefill_lease: sent.prefill_lease,
                    first_token: 1,
                    first_token_logprob: None,
                    sealed_pages: 1,
                    tail_pages: vec![],
                    state_slots: vec![],
                    prompt_usage: Default::default(),
                },
                sealed: vec![(PageKey(17), vec![])],
                error: None,
            }),
        );
        (r, sent, d)
    }

    #[test]
    fn handoff_keeps_prefill_workspace_while_the_old_decoder_retires() {
        let (mut r, sent, d) = queued_handoff();
        assert!(r.retiring.contains_key(&sent.req_id));
        r.validate_migrated_graph().unwrap();
        let decoder = r.cluster.replica(d).unwrap();
        let h = &mut r.decode_queue.get_mut(sent.req_id).unwrap().handoff;
        h.prefill_node = decoder.node_id;
        h.prefill_replica = d;
        assert!(r.validate_migrated_graph().is_err());
    }

    #[test]
    fn offload_keeps_a_queue_pin_and_detached_reader_until_their_receipts() {
        let (mut r, sent, _) = queued_handoff();
        let id = sent.req_id;
        r.on_preparation_cancelled(id, sent.decode_lease);
        let h = &r.decode_queue.get(id).unwrap().handoff;
        let node = h.prefill_node;
        let domain = r.cluster.replica(h.prefill_replica).unwrap().domain.clone();
        let region = r.cache.add_staging_region(&domain, KindId(0), 2).unwrap();
        r.cluster.register_handoff_staging(
            node,
            domain,
            2,
            vec![(KindId(0), region)],
            vec![],
            vec![RegionMeta {
                region,
                node,
                kind: KindId(0),
                slots: 2,
                tier: CacheTier::HostLocal,
                scope: StorageScope::Local,
                draining: false,
                exports: vec![],
            }],
        );
        r.try_offload_handoff(id);
        let ticket = r.decode_queue.get(id).unwrap().offload_ticket.unwrap();
        r.validate_migrated_graph().unwrap();
        r.on_handoff_offloaded(HandoffOffloadedMsg {
            req_id: id,
            ticket,
            ok: true,
        });
        assert!(r.decode_queue.get(id).unwrap().pin.is_some());
        r.validate_migrated_graph().unwrap();
        r.on_frontier_producer(
            node,
            crate::wire::FrontierProducer::Drained {
                req_id: id,
                lease: sent.prefill_lease,
            },
        );
        assert_eq!(r.cache.live_lease_count(), 0);
        r.validate_migrated_graph().unwrap();
        let grant = r
            .decode_queue
            .get(id)
            .unwrap()
            .staging_grant
            .as_ref()
            .unwrap();
        r.cluster.free_handoff_staging(grant);
        assert!(r.validate_migrated_graph().is_err());
    }
}
