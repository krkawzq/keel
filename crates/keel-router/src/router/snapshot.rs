use super::*;

/// A node may own both sides of a single handoff, supply multiple loads,
/// or follow multiple replicas. Deduplicate within each ownership record
/// without allocating a set for every request.
#[derive(Default)]
struct NodeActivity {
    count: u32,
    last_record: usize,
}

impl<P: RouterPolicy> Router<P> {
    fn snapshot_activity(&self) -> HashMap<NodeId, NodeActivity> {
        let mut followers = HashMap::new();
        for n in self.cluster.all_nodes() {
            for &r in self.remote_replicas_for(n.id) {
                followers.entry(r).or_insert_with(Vec::new).push(n.id);
            }
        }
        let mut activity = HashMap::<NodeId, NodeActivity>::new();
        let mut record = 0;
        let mut begin = || {
            record += 1;
            record
        };
        let mut add = |record, node: Option<NodeId>, replica: Option<ReplicaId>| {
            let remote = replica.and_then(|id| followers.get(&id));
            for n in node
                .into_iter()
                .chain(remote.into_iter().flatten().copied())
            {
                let entry = activity.entry(n).or_default();
                if entry.last_record != record {
                    entry.last_record = record;
                    entry.count = entry.count.saturating_add(1);
                }
            }
        };
        for state in self.active.values() {
            let record = begin();
            for d in state.dependencies() {
                add(record, Some(d.node), d.replica);
                for &node in d.sources {
                    add(record, Some(node), None);
                }
            }
        }
        for permit in self.fleet.requests.values() {
            let record = begin();
            for (node, replica) in self.fleet.dependencies(permit) {
                add(record, node, Some(replica));
            }
        }
        for tier in self.decode_queue.tiers() {
            for e in self.decode_queue.iter_tier(tier) {
                add(
                    begin(),
                    Some(e.handoff.prefill_node),
                    Some(e.handoff.prefill_replica),
                );
            }
        }
        for a in self.retiring.values() {
            let record = begin();
            add(record, Some(a.node), Some(a.replica));
            for &node in &a.load_sources {
                add(record, Some(node), None);
            }
        }
        for p in self.vision.values() {
            add(begin(), Some(p.node), Some(p.replica));
        }
        for (id, node) in self.movement.node_dependencies() {
            if !self.active.get(&id).is_some_and(|s| s.touches(node)) {
                add(begin(), Some(node), None);
            }
        }
        activity
    }

    pub(super) fn resolve_admin_node(
        &self,
        node_id: Option<NodeId>,
        node_name: Option<&str>,
    ) -> Result<NodeId, String> {
        if let Some(id) = node_id {
            if self.cluster.node(id).is_some() {
                return Ok(id);
            }
            return Err(format!("unknown node {id:?}"));
        }
        if let Some(name) = node_name {
            if let Some(id) = self
                .cluster
                .node_by_name(name)
                .or_else(|| self.cluster.node_by_proc(name))
            {
                return Ok(id);
            }
            return Err(format!("unknown node name '{name}'"));
        }
        Err("either node_id or node_name must be provided".into())
    }

    /// Returns a detailed cluster status snapshot for the Gateway Admin HTTP API.
    pub fn admin_cluster_status(&self) -> AdminClusterStatusReply {
        self.cluster_snapshot(true)
    }

    pub(super) fn cluster_summary(&self) -> crate::wire::fleet::ClusterSummary {
        use crate::wire::fleet::{ClusterSummary, FleetStatus, HostStatus, PlacementStatus};
        let now = Instant::now();
        let hosts = self
            .cluster
            .all_nodes()
            .map(|n| {
                let inv = n.inventory.as_ref();
                let gpus = inv.map_or(&[][..], |i| i.gpus.as_slice());
                HostStatus {
                    node: n.id,
                    heartbeat_age_ms: now.saturating_duration_since(n.last_heartbeat).as_millis()
                        as u64,
                    cpu_cores: inv.map(|i| i.cpu_cores),
                    host_bytes: n.host_mem_bytes,
                    host_kv_budget_bytes: inv.map(|i| i.host_kv_budget_bytes),
                    gpu_names: gpus.iter().map(|g| g.name.clone()).collect(),
                    gpu_bytes: gpus.iter().map(|g| g.vram_bytes).collect(),
                    rdma_nics: inv.map(|i| i.rdma_nics.clone()).unwrap_or_default(),
                }
            })
            .collect();
        let planner = self.resource_policy.as_deref();
        let placements = self
            .cluster
            .all_replicas()
            .map(|r| {
                let change = self.role_changes.get(&r.id);
                PlacementStatus {
                    replica: r.id,
                    workspace: r.workspace_pool,
                    target_tier: change.and_then(|p| p.command.tier.clone()),
                    pending_reason: change.map(|p| p.reason.to_owned()),
                    managed: planner.is_some_and(|p| p.manages_model(r.model_id())),
                }
            })
            .collect();
        let (regions, frontiers) = self.cache.registrations(&self.cluster);
        let mut status = self.cluster_snapshot(false);
        let policy = status.qos.take();
        ClusterSummary {
            status,
            fleet: FleetStatus {
                hosts,
                placements,
                regions,
                frontiers,
                policy,
            },
        }
    }

    fn cluster_snapshot(&self, include_execution: bool) -> AdminClusterStatusReply {
        let activity = self.snapshot_activity();
        let mut resources = self.resource_snapshots();
        let nodes = self
            .cluster
            .all_nodes()
            .map(|n| {
                let replicas = n
                    .replica_ids
                    .iter()
                    .filter_map(|&rid| self.cluster.replica(rid))
                    .map(|r| {
                        let resource = self
                            .resources
                            .get(&r.id)
                            .cloned()
                            .unwrap_or_else(|| ReplicaResource::new(r));
                        let home_tier = resource.home_tier.clone();
                        let preempted = r.role == ReplicaRole::Decode
                            && resource.base_tier.is_some()
                            && r.tier != resource.base_tier;
                        let decode_batch_limit =
                            r.role.can_decode().then(|| self.decode_capacity(r));
                        let draining_other_tier_seqs =
                            resource.draining_other_tier_decodes(r.tier.as_ref());
                        AdminReplicaStatus {
                            retained_checkpoints: self.cache.checkpoint_count(r.workspace_pool)
                                as u64,
                            arenas: self.cache.workspace_arenas(r),
                            resource,
                            execution: if include_execution {
                                self.fleet.receipt(r.id).cloned()
                            } else {
                                None
                            },
                            role_generation: r.role_generation,
                            pending_role: r.pending_role,
                            restart_supported: r.capabilities.has_feature("supervised_restart_v1"),
                            restart_pending: self.restart_pending(r.id),
                            replica_id: r.id,
                            role: r.role,
                            tier: r.tier.clone(),
                            model_id: r.model_id().to_string(),
                            healthy: r.healthy,
                            draining: r.draining,
                            admin_draining: r.admin_draining,
                            active_seqs: r.load.active_seqs,
                            reserved_seqs: r.reserved_seqs,
                            max_seqs: r.capabilities.max_seqs,
                            free_kv_slots: r.load.free_kv_slots,
                            free_handoff_slots: self
                                .cache
                                .pool_handoff_available(r.workspace_pool)
                                .unwrap_or(0),
                            sched: r.prefill_telemetry(),
                            home_tier,
                            preempted,
                            decode_batch_limit,
                            draining_other_tier_seqs,
                            decoded_tokens: r.load.decoded_tokens,
                            replica_epoch: r.replica_epoch,
                            health_state: r.health_state.clone(),
                        }
                    })
                    .collect();
                let pp = self.cluster.preprocess_worker(n.id);
                let members = n
                    .assignment
                    .iter()
                    .flat_map(|a| &a.replicas)
                    .filter_map(|r| {
                        let group = &r.execution.group;
                        let local = r.execution.local_plan().ok()?;
                        Some(crate::wire::AdminMemberStatus {
                            group: group.name.clone(),
                            epoch: group.epoch,
                            endpoint: r.ep_name.clone(),
                            member: r.execution.member,
                            coordinator: group.members.first()?.node,
                            parallelism: group.parallelism.clone(),
                            ranks: local.ranks.clone(),
                            devices: local.devices.clone(),
                        })
                    })
                    .collect();
                AdminNodeStatus {
                    members,
                    runtime_resources: resources.remove(&n.id).unwrap_or_default(),
                    state: self.runtime_state(n),
                    unfenced_operations: self.unfenced_operations(n.id) as u64,
                    node_id: n.id,
                    name: n.name.clone(),
                    proc_name: n.proc_name.clone(),
                    incarnation: n.incarnation,
                    lifecycle: n.lifecycle,
                    healthy: n.healthy,
                    labels: n.labels.clone(),
                    role_hint: n.role_hint.clone(),
                    assignment_generation: n.assignment_generation,
                    has_preprocess: pp.is_some(),
                    preprocess_draining: pp.is_some_and(|w| w.draining),
                    local: n.peer == Some(Peer::LOCAL),
                    replicas,
                    region_count: n.region_ids.len() as u32,
                    active_requests: activity.get(&n.id).map_or(0, |s| s.count),
                    kv_migration: self.migrations.progress(n.id),
                }
            })
            .collect();
        AdminClusterStatusReply {
            qos: self.resource_policy.as_ref().and_then(|p| p.tier_policy()),
            epoch: self.master_epoch().to_string(),
            sequence: self.event_sequence(),
            prefill_planning: self.policy.prefill_planning().to_vec(),
            cache_usage: self.accounting.snapshot(),
            cache_pools: self.cache.pool_status(&self.cluster),
            history: self
                .usage_policy
                .as_ref()
                .map(|p| p.history_stats())
                .unwrap_or_default(),
            group_load: self.group_load(Instant::now()),
            nodes,
            prefill_queue_len: self.prefill_queue.len() as u32,
            decode_queue_len: self.decode_queue.len() as u32,
            active_requests: self.active_count() as u32,
            frontier_metrics: self.frontier_metrics(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::default_policy;
    use crate::router::handoff_tests::{fixtures, register};

    #[test]
    fn overlapping_load_and_handoff_dependencies_count_once_even_during_cancel() {
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let p = register(&mut router, "p", ReplicaRole::Prefill);
        let d = register(&mut router, "d", ReplicaRole::Decode);
        let id = ReqId(99);
        assert!(
            router
                .submit_job(fixtures::make_job(id.0, "model", vec![1; 17], vec![17]))
                .accepted
        );
        router.step();
        let RouterAction::RunPrefill { cmd, .. } = router.take_actions().remove(0) else {
            panic!("expected prefill");
        };
        router.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            req_id: id,
            replica_id: p,
            prefill_lease: cmd.lease,
            computed_tokens: 0,
            remaining_tokens: 17,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
        router.take_actions();
        let Some(RequestState::Prefill(state)) = router.active.get_mut(&id) else {
            panic!("expected bound prefill");
        };
        let target = state.binding.as_mut().unwrap().d.as_mut().unwrap();
        assert_eq!(target.replica, d);
        target.load_sources.push(state.p.node);
        state.p.load_sources.push(target.node);

        for cancel in [false, true] {
            if cancel {
                router.cancel_job(id);
                assert!(matches!(
                    router.active.get(&id),
                    Some(RequestState::Cancelling(_))
                ));
            }
            let snapshot = router.admin_cluster_status();
            assert_eq!(snapshot.nodes.len(), 2);
            for node in snapshot.nodes {
                assert_eq!(node.active_requests, 1);
                assert_eq!(
                    node.active_requests,
                    router.count_active_requests_on_node(node.node_id)
                );
            }
        }
    }

    #[test]
    fn cluster_views_count_staging_once_per_owner_and_reflect_removals() {
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let replicas: Vec<_> = (0..64)
            .map(|n| register(&mut router, &format!("p{n}"), ReplicaRole::Prefill))
            .collect();
        for id in 0..4096 {
            let rep = router
                .cluster
                .replica(replicas[id as usize % replicas.len()])
                .unwrap();
            router.decode_queue.push(DecodeQueueEntry {
                job: fixtures::make_job(id, "model", vec![1; 17], vec![17]),
                handoff: crate::HandoffDesc {
                    req_id: ReqId(id),
                    prefill_node: rep.node_id,
                    prefill_replica: rep.id,
                    prefill_lease: LeaseId(id),
                    first_token: 1,
                    first_token_logprob: None,
                    sealed_pages: 0,
                    tail_pages: vec![],
                    state_slots: vec![],
                    prompt_usage: PromptUsage::default(),
                },
                location: HandoffLocation::OnPrefillGpu,
                pin: None,
                offload_ticket: None,
                staging_grant: None,
                enqueued_at: Instant::now(),
            });
        }
        let full = router.admin_cluster_status();
        assert_eq!(full.nodes.len(), replicas.len());
        assert!(full.nodes.iter().all(|n| n.active_requests == 64));
        for id in (0..4096).step_by(2) {
            router.decode_queue.remove(ReqId(id)).unwrap();
        }
        let summary = router.cluster_summary();
        for n in summary.status.nodes {
            assert_eq!(
                n.active_requests,
                router.count_active_requests_on_node(n.node_id)
            );
        }
    }
}
