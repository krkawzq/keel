//! Owner-thread updates retain leases, queues, registered nodes and manual limits.
use super::*;

impl<P: RouterPolicy> Router<P> {
    pub fn usage_mut<T: crate::UsagePolicy>(&mut self) -> Option<&mut T> {
        let usage = self.usage_policy.as_deref_mut()?;
        (usage as &mut dyn std::any::Any).downcast_mut()
    }

    /// Namespace changes require a new physical cache. The caller validates
    /// queue quotas against the candidate limits before installing them.
    pub fn tune_limits(&mut self, mut config: RouterConfig) {
        config.physical = self.config.physical;
        self.prefill_queue.set_limits(
            config.max_prefill_queue_requests,
            config.max_prefill_queue_bytes,
        );
        self.heartbeat_check = None;
        self.cache
            .set_min_frontier_branch_tokens(config.min_frontier_branch_tokens);
        self.cache.set_eviction_factory(config.eviction.clone());
        self.config = config;
    }

    /// Install a policy compiled for the same model scope, then refresh
    /// derived quotas and planner grants before the next dispatch.
    pub fn tune_policy(&mut self, policy: P) {
        self.resource_policy = None;
        self.role_policy = None;
        self.next_role_sample = None;
        self.reset_planner_limits();
        self.refresh_policy(policy);
    }

    /// Replace routing and resource policies in the same owner turn. The
    /// previous resource policy must still own its clocks during inheritance.
    pub fn tune_policy_with_resources<R: crate::resource::ResourcePolicy>(
        &mut self,
        policy: P,
        resources: R,
    ) -> Result<(), String> {
        self.try_set_resource_policy(resources)?;
        self.refresh_policy(policy);
        Ok(())
    }

    fn refresh_policy(&mut self, policy: P) {
        let enabled = policy.prefill_share_barrier();
        let barrier_changed = self.policy.prefill_share_barrier() != enabled;
        self.prefill_queue.quotas = policy.queue_quotas().into_iter().collect();
        self.policy = policy;
        self.decode_changed = true;
        if barrier_changed && !self.managed_worker_tuning {
            let mut targets: Vec<_> = self
                .cluster
                .all_replicas()
                .filter(|r| {
                    self.cluster.node(r.node_id).is_some_and(|n| {
                        n.healthy
                            && matches!(
                                n.lifecycle,
                                NodeLifecycle::Starting
                                    | NodeLifecycle::Active
                                    | NodeLifecycle::Cordoned
                                    | NodeLifecycle::Draining
                                    | NodeLifecycle::Paused
                            )
                    })
                })
                .map(|r| (r.id, r.node_id))
                .collect();
            targets.sort_unstable_by_key(|&(id, _)| id);
            for (replica_id, node_id) in targets {
                self.actions.push(RouterAction::UpdateReplicaSchedParams {
                    node_id,
                    cmd: UpdateReplicaSchedParamsCmd {
                        replica_id,
                        prefill_assembly: None,
                        prefill_share_barrier: Some(enabled),
                    },
                });
            }
        }
    }
}

use crate::wire::{NodeTuning, TUNE_NODE, TuneNode, TuningAck, TuningStamp};

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Fanout {
    revision: u64,
    settings: NodeTuning,
    overrides: BTreeMap<String, NodeTuning>,
    preprocess: Vec<u8>,
    assembly: Option<PrefillAssemblyConfig>,
    #[serde(default)]
    prefill_share_barrier: Option<bool>,
    #[serde(with = "crate::cluster::migration::optional")]
    pub(super) next: Option<Instant>,
    acks: HashMap<NodeId, TuningAck>,
}

impl Fanout {
    pub(super) fn check_migration(&self, cluster: &ClusterState) -> Result<(), String> {
        if self.revision > 0
            && cluster
                .all_nodes()
                .filter_map(|node| self.stamp(node))
                .any(|stamp| self.result(stamp).is_none())
        {
            return Err("node tuning acknowledgements are outstanding".into());
        }
        Ok(())
    }

    fn stamp(&self, node: &NodeState) -> Option<TuningStamp> {
        if !node.healthy || node.control_addr.is_none() {
            return None;
        }
        Some(TuningStamp {
            revision: self.revision,
            node_id: node.id,
            incarnation: node.incarnation,
            assignment_generation: node.assignment_generation,
            replica: *node.replica_ids.first()?,
        })
    }
    fn result(&self, stamp: TuningStamp) -> Option<TuningAck> {
        self.acks
            .get(&stamp.node_id)
            .filter(|ack| ack.stamp == stamp)
            .copied()
    }
    pub(super) fn ack(&mut self, cluster: &ClusterState, ack: TuningAck) {
        if self.revision > 0
            && cluster.node(ack.stamp.node_id).and_then(|n| self.stamp(n)) == Some(ack.stamp)
        {
            self.acks.insert(ack.stamp.node_id, ack);
        }
    }
    pub(super) fn drive(
        &mut self,
        cluster: &ClusterState,
        sessions: &session::NodeSessions,
        ep: &Endpoint,
        now: Instant,
    ) {
        if self.next.is_none_or(|next| now < next) {
            return;
        }
        self.next = Some(now + Duration::from_millis(500));
        self.acks
            .retain(|id, _| cluster.node(*id).is_some_and(|n| !n.replica_ids.is_empty()));
        for node in cluster.all_nodes() {
            let Some(stamp) = self.stamp(node) else {
                continue;
            };
            if self.result(stamp).is_some() {
                continue;
            }
            let Some(target) = sessions.target(node.control_addr.unwrap(), node.id) else {
                continue;
            };
            let preprocess = if cluster.preprocess_worker(node.id).is_some() {
                self.preprocess.clone()
            } else {
                Vec::new()
            };
            let cmd = TuneNode {
                stamp,
                settings: self
                    .overrides
                    .get(&node.name)
                    .copied()
                    .unwrap_or(self.settings),
                assembly: self.assembly,
                prefill_share_barrier: self.prefill_share_barrier,
                preprocess,
            };
            let _ = ep.send_notify(
                target,
                &TUNE_NODE,
                cmd,
                SendOpts {
                    prio: Prio::Normal,
                    flush: Flush::Now,
                },
            );
        }
    }
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    /// Do not enqueue a backlog of stale settings on a blocked link. Retry
    /// only the latest revision for each unacknowledged registration.
    pub fn tune_nodes(
        &mut self,
        revision: u64,
        settings: NodeTuning,
        overrides: BTreeMap<String, NodeTuning>,
        assembly: Option<PrefillAssemblyConfig>,
        preprocess: Vec<u8>,
    ) -> usize {
        self.router.initial_assembly = assembly;
        self.tuning = Fanout {
            revision,
            settings,
            overrides,
            assembly,
            prefill_share_barrier: self
                .router
                .managed_worker_tuning
                .then(|| self.router.policy.prefill_share_barrier()),
            preprocess,
            next: Some(Instant::now()),
            acks: HashMap::new(),
        };
        self.router
            .cluster
            .all_nodes()
            .filter(|n| self.tuning.stamp(n).is_some())
            .map(|n| n.replica_ids.len())
            .sum()
    }
    pub fn tuning_status(&self) -> Vec<(TuningStamp, Option<TuningAck>)> {
        self.router
            .cluster
            .all_nodes()
            .filter_map(|n| {
                let stamp = self.tuning.stamp(n)?;
                Some((stamp, self.tuning.result(stamp)))
            })
            .collect()
    }
}
