//! Placement commits are single-writer transactions. Every participant must
//! still own its advertised inventory before the first command becomes visible.
use super::*;
use crate::{AssignedReplicaSpec, ExecutionGroup, wire::ReplicaRegistration};

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct ExecutionRegistry {
    /// Monotonic across replacements of every physical member in this master.
    epoch: u64,
    /// A standby decision is also binding on plans triggered by later arrivals.
    standby: HashSet<NodeId>,
    /// Only distributed coordinators have a runtime entry. One rank never
    /// appears as a separate scheduling target.
    pub(super) active: BTreeMap<ReplicaId, ExecutionGroup>,
    #[serde(skip)]
    followers: BTreeMap<NodeId, Vec<ReplicaId>>,
}

impl ExecutionRegistry {
    pub(super) fn rebuild(&mut self, cluster: &ClusterState) -> Result<(), String> {
        if self.standby.iter().any(|&id| cluster.node(id).is_none()) {
            return Err("unknown standby node".into());
        }
        self.followers.clear();
        for (&id, group) in &self.active {
            group.validate()?;
            if !group.distributed() || group.epoch > self.epoch {
                return Err("invalid execution group epoch or size".into());
            }
            for (index, member) in group.members.iter().enumerate() {
                let node = cluster
                    .node(member.node)
                    .ok_or("missing execution member")?;
                if member.incarnation != node.incarnation
                    || !node.assignment.as_ref().is_some_and(|a| {
                        distributed(a).any(|r| {
                            r.execution.group == *group && r.execution.member as usize == index
                        })
                    })
                {
                    return Err("stale execution member".into());
                }
                if index > 0 {
                    self.followers.entry(member.node).or_default().push(id);
                } else if !node.replica_ids.contains(&id) {
                    return Err("missing execution coordinator".into());
                }
            }
        }
        Ok(())
    }

    /// Planning and commit must agree on standby and teardown ownership.
    /// A rejected first match can otherwise hide every feasible alternative.
    fn eligible(
        &self,
        node: &NodeState,
        automatic: bool,
        chunks: &ChunkService,
        fences: &io_fence::IoFences,
        management: &lifecycle::Management,
    ) -> bool {
        node.can_change_assignment()
            && !node.healthy
            && node.assignment_generation != u64::MAX
            && (!automatic
                || (node.assignment_generation == 0
                    && !self.standby.contains(&node.id)
                    && !management.busy(node.id)))
            && !chunks.contains(&node.proc_name)
            && fences.pending(node.id) == (0, 0)
    }

    pub(super) fn standby(&mut self, node: NodeId) {
        self.standby.insert(node);
    }

    pub(super) fn forget(&mut self, node: NodeId) {
        self.standby.remove(&node);
        self.followers.remove(&node);
        self.active.retain(|_, group| group.members[0].node != node);
    }
}

fn distributed(assignment: &NodeAssignment) -> impl Iterator<Item = &AssignedReplicaSpec> {
    assignment
        .replicas
        .iter()
        .filter(|r| r.execution.group.distributed())
}

impl<P: RouterPolicy> Router<P> {
    /// The committed placement is available immediately after coordinator
    /// registration, including while peers are still preparing.
    pub fn execution_group(&self, replica: ReplicaId) -> Option<&ExecutionGroup> {
        self.executions.active.get(&replica)
    }

    pub(super) fn plan_workloads(
        &mut self,
        id: NodeId,
        automatic: bool,
    ) -> Result<Vec<(NodeId, NodeAssignment)>, String> {
        let node = self.cluster.node(id).ok_or("unknown assignment target")?;
        let planner = self
            .node_assigner
            .as_mut()
            .ok_or("missing workload assigner")?;
        planner.plan_assignments(node, &self.cluster, &|candidate| {
            self.executions.eligible(
                candidate,
                automatic,
                &self.chunks,
                &self.io_fences,
                &self.management,
            )
        })
    }

    /// Validate and reserve a complete batch before dispatching any workload.
    /// All participants must have reported inventory and be in standby.
    pub fn assign_batch(&mut self, batch: Vec<(NodeId, NodeAssignment)>) -> Result<(), String> {
        self.assign_workloads(batch, None)
    }

    pub(super) fn assign_workloads(
        &mut self,
        mut batch: Vec<(NodeId, NodeAssignment)>,
        joining: Option<NodeId>,
    ) -> Result<(), String> {
        if batch.is_empty() {
            return Ok(());
        }
        let mut members = HashSet::new();
        let mut groups = HashMap::new();
        for (id, assignment) in &batch {
            if !members.insert(*id) {
                return Err(format!("duplicate assignment for node {id:?}"));
            }
            let n = self.cluster.node(*id).ok_or("unknown assignment target")?;
            if !self.executions.eligible(
                n,
                joining.is_some(),
                &self.chunks,
                &self.io_fences,
                &self.management,
            ) {
                return Err(format!("node {id:?} is unavailable for assignment"));
            }
            let inventory = n.inventory.as_ref();
            if inventory.is_none() && distributed(assignment).next().is_some() {
                return Err("distributed placement requires managed members".into());
            }
            let mut devices = HashSet::new();
            let mut endpoints = HashSet::new();
            for r in &assignment.replicas {
                let execution = &r.execution;
                execution.validate()?;
                let local = execution.local_plan()?;
                let group = &execution.group;
                if r.ep_name.trim().is_empty() || !endpoints.insert(&r.ep_name) {
                    return Err("empty or duplicate execution endpoint".into());
                }
                if (group.distributed()
                    || local.node != NodeId(0)
                    || local.incarnation != IncarnationId(0))
                    && (local.node != *id || local.incarnation != n.incarnation)
                {
                    return Err("stale or misdirected member assignment".into());
                }
                for device in &local.devices {
                    if !devices.insert(device)
                        || !inventory
                            .is_some_and(|inv| inv.gpus.iter().any(|g| &g.device_id == device))
                    {
                        return Err(format!("repeated or unknown device {device} on {id:?}"));
                    }
                }
                if !group.distributed() {
                    continue;
                }
                let (first, model, count) = groups.entry(group.name.as_str()).or_insert((
                    r,
                    assignment.model_config_json.as_str(),
                    0usize,
                ));
                if first.execution.group != *group
                    || *model != assignment.model_config_json
                    || first.extra_config_json != r.extra_config_json
                    || first.role != r.role
                    || first.ep_name != r.ep_name
                    || first.tier != r.tier
                {
                    return Err(format!("inconsistent group {}", group.name));
                }
                *count += 1;
            }
        }
        if joining.is_some_and(|id| !members.contains(&id)) {
            return Err("automatic batch does not contain the arriving node".into());
        }
        // Node IDs, endpoints and the local member index are all unique.
        // Equality of the full placement and cardinality proves complete coverage.
        if groups
            .values()
            .any(|(r, _, count)| r.execution.group.members.len() != *count)
        {
            return Err("incomplete execution group".into());
        }
        if !groups.is_empty()
            && self.cluster.all_nodes().any(|n| {
                n.lifecycle != NodeLifecycle::Stopped
                    && n.assignment.as_ref().is_some_and(|a| {
                        distributed(a).any(|r| groups.contains_key(r.execution.group.name.as_str()))
                    })
            })
        {
            return Err("execution group already reserved".into());
        }
        let mut epoch = if self.executions.epoch == 0 {
            self.master_epoch() >> 1
        } else {
            self.executions.epoch
        };
        if !groups.is_empty() {
            epoch = epoch.checked_add(1).ok_or("execution epoch exhausted")?;
        }
        for (id, a) in &mut batch {
            let node = self.cluster.node(*id).unwrap();
            a.generation = (node.assignment_generation + 1).max(a.generation);
            for r in &mut a.replicas {
                let group = &mut r.execution.group;
                if group.distributed() {
                    group.epoch = epoch;
                } else {
                    let member = &mut group.members[0];
                    member.node = *id;
                    member.incarnation = node.incarnation;
                    group.epoch = a.generation;
                    if group.name.is_empty() {
                        group.name = format!("{}/{}", node.name, r.ep_name);
                    }
                }
            }
        }
        self.executions.epoch = epoch;
        for (id, assignment) in &batch {
            self.io_fences.forget_empty(*id);
            let node = self.cluster.node_mut(*id).unwrap();
            node.assignment_generation = assignment.generation;
            node.assignment = Some(assignment.clone());
            node.lifecycle = NodeLifecycle::Starting;
        }
        for (id, assignment) in batch {
            self.started_loading(id);
            if Some(id) != joining {
                self.actions.push(RouterAction::AssignNodeSpec {
                    node_id: id,
                    cmd: AssignNodeSpecCmd {
                        node_id: id,
                        incarnation: self.cluster.node(id).unwrap().incarnation,
                        assignment,
                    },
                });
            }
        }
        Ok(())
    }

    pub(super) fn reassign_node(
        &mut self,
        node_id: NodeId,
        assignment: NodeAssignment,
    ) -> Result<(), String> {
        self.assign_batch(vec![(node_id, assignment)])
    }

    /// A NodeAgent tears down a workload and its local transports together.
    /// Follow only exact member identities, never host names or network peers.
    pub(super) fn execution_cohort(&self, seeds: &[NodeId]) -> Vec<NodeId> {
        let mut cohort: Vec<_> = seeds.to_vec();
        let mut i = 0;
        while i < cohort.len() {
            let id = cohort[i];
            i += 1;
            let Some(node) = self.cluster.node(id) else {
                continue;
            };
            let Some(assignment) = &node.assignment else {
                continue;
            };
            for r in distributed(assignment) {
                let g = &r.execution.group;
                for m in &g.members {
                    if !cohort.contains(&m.node)
                        && self.cluster.node(m.node).is_some_and(|n| {
                            n.incarnation == m.incarnation
                                && n.assignment.as_ref().is_some_and(|a| {
                                    distributed(a).any(|p| {
                                        p.execution.group.epoch == g.epoch
                                            && p.execution.group.name == g.name
                                    })
                                })
                        })
                    {
                        cohort.push(m.node);
                    }
                }
            }
        }
        cohort.sort_unstable();
        cohort.dedup();
        cohort
    }

    pub(super) fn distributed_assignment(&self, id: NodeId) -> Option<&NodeAssignment> {
        self.cluster
            .node(id)?
            .assignment
            .as_ref()
            .filter(|a| distributed(a).next().is_some())
    }

    pub(super) fn validate_coordinators(
        &self,
        req: &RegisterNodeReq,
    ) -> Result<(), ClusterCacheError> {
        let Some(a) = req.node_id.and_then(|id| self.distributed_assignment(id)) else {
            return Ok(());
        };
        let mut expected: HashMap<_, _> = a
            .replicas
            .iter()
            .filter(|r| r.execution.is_coordinator())
            .map(|r| (&r.ep_name, r))
            .collect();
        for reg in &req.replicas {
            let (ep, role, tier) = match reg {
                ReplicaRegistration::Leased(n) | ReplicaRegistration::Private(n) => {
                    (&n.ep_name, n.role, &n.tier)
                }
                ReplicaRegistration::Managed(n) => (&n.ep_name, n.role, &n.tier),
            };
            if expected
                .remove(ep)
                .is_none_or(|r| r.role != role || &r.tier != tier)
            {
                return Err(ClusterCacheError::Other(
                    "unassigned coordinator endpoint, role or tier".into(),
                ));
            }
        }
        if !expected.is_empty() {
            return Err(ClusterCacheError::Other(
                "missing coordinator endpoint".into(),
            ));
        }
        Ok(())
    }

    pub(super) fn bind_coordinator(&mut self, node: NodeId, ep: &str, replica: ReplicaId) {
        if let Some(group) = self.distributed_assignment(node).and_then(|a| {
            distributed(a)
                .find(|r| r.ep_name == ep && r.execution.is_coordinator())
                .map(|r| r.execution.group.clone())
        }) {
            for m in group.members.iter().skip(1) {
                self.executions
                    .followers
                    .entry(m.node)
                    .or_default()
                    .push(replica);
            }
            self.executions.active.insert(replica, group);
        }
    }

    /// Include remote work owned by a coordinated replica in maintenance
    /// barriers without waiting on unrelated local queues of that coordinator.
    pub(super) fn remote_replicas_for(&self, node: NodeId) -> &[ReplicaId] {
        self.executions
            .followers
            .get(&node)
            .map_or(&[], Vec::as_slice)
    }

    /// Logical workspaces can depend on this member even though only their
    /// coordinator registered a replica. Maintenance and inspection use the
    /// same set of regions, including non-serving followers.
    pub(super) fn dependent_regions<'a>(
        &'a self,
        node: &'a NodeState,
    ) -> impl Iterator<Item = RegionId> + 'a {
        node.region_ids.iter().copied().chain(
            self.remote_replicas_for(node.id)
                .iter()
                .filter_map(|&id| self.cluster.replica(id))
                .flat_map(|rep| rep.workspace_regions.iter().copied())
                .filter(|&id| {
                    self.cluster
                        .region(id)
                        .is_some_and(|meta| meta.exports.iter().any(|shard| shard.node == node.id))
                }),
        )
    }

    /// Update the cached admission mask on membership transitions only.
    /// Heartbeat pressure or admin resume on one member cannot reopen a
    /// partially prepared group.
    pub(super) fn refresh_execution_groups(&mut self, node: NodeId) {
        if self.executions.active.is_empty() {
            return;
        }
        for (&id, group) in &self.executions.active {
            if !group.members.iter().any(|m| m.node == node) {
                continue;
            }
            let ready = group.members.iter().all(|m| {
                self.cluster.node(m.node).is_some_and(|n| {
                    n.healthy
                        && n.incarnation == m.incarnation
                        && n.lifecycle == NodeLifecycle::Active
                })
            });
            if let Some(replica) = self.cluster.replica_mut(id) {
                replica.admin_draining = !ready;
            }
            self.fleet.set_group_ready(id, ready);
        }
        self.prefill_changed = true;
        self.decode_changed = true;
        self.invalidate_limits();
    }
}

#[cfg(test)]
mod migration_tests {
    use super::*;
    use crate::{MemberAssignment, MemberPlan};

    #[test]
    fn rebuild_distributed_group_checks_member_incarnations_and_epoch() {
        let mut router = Router::new(crate::defaults::default_policy(), RouterConfig::default());
        let id = handoff_tests::register(&mut router, "leader", ReplicaRole::Prefill);
        let leader = router.cluster.replica(id).unwrap().node_id;
        let follower = router
            .register_node(
                handoff_tests::fixtures::register_req("follower", None, vec![], vec![]),
                None,
                None,
            )
            .unwrap()
            .node_id;
        let mut group = MemberAssignment::local(1, vec![]).group;
        group.name = "group".into();
        group.members[0].node = leader;
        group.epoch = 23;
        group.members.push(MemberPlan {
            node: follower,
            incarnation: IncarnationId::default(),
            devices: vec![],
            ranks: vec![1],
        });
        for (member, node) in [leader, follower].into_iter().enumerate() {
            router.cluster.node_mut(node).unwrap().assignment = Some(NodeAssignment {
                replicas: vec![AssignedReplicaSpec {
                    role: ReplicaRole::Prefill,
                    tier: None,
                    ep_name: "leader".into(),
                    execution: MemberAssignment {
                        group: group.clone(),
                        member: member as u32,
                    },
                    extra_config_json: String::new(),
                }],
                ..Default::default()
            });
        }
        router.executions.epoch = group.epoch;
        router.bind_coordinator(leader, "leader", id);
        let bytes = rmp_serde::to_vec_named(&router.executions).unwrap();
        let mut registry: ExecutionRegistry = rmp_serde::from_slice(&bytes).unwrap();
        registry.rebuild(&router.cluster).unwrap();
        assert_eq!(registry.followers[&follower], [id]);
        registry.epoch -= 1;
        assert!(registry.rebuild(&router.cluster).is_err());
        registry.epoch += 1;
        router.cluster.node_mut(follower).unwrap().incarnation = IncarnationId(9);
        assert!(registry.rebuild(&router.cluster).is_err());
    }
}
