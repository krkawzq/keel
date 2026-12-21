//! Validate a reply against the exact request before touching any active layout.
use super::*;
use keel_router::wire::RegisteredResources;

#[derive(Clone, Copy)]
enum Resources {
    Managed(usize),
    Private,
    Leased,
}

pub(super) struct RegistrationShape {
    node: Option<NodeId>,
    replicas: Vec<Resources>,
    hosts: Vec<Vec<KindId>>,
    frontiers: Vec<Vec<KindId>>,
    staging: Vec<KindId>,
}

impl RegistrationShape {
    pub fn capture(req: &RegisterNodeReq) -> Self {
        Self {
            node: req.node_id,
            replicas: req
                .replicas
                .iter()
                .map(|r| match r {
                    ReplicaRegistration::Managed(m) => Resources::Managed(m.slots_per_kind.len()),
                    ReplicaRegistration::Private(_) => Resources::Private,
                    ReplicaRegistration::Leased(_) => Resources::Leased,
                })
                .collect(),
            hosts: req
                .host_pools
                .iter()
                .map(|p| p.slots_per_kind.iter().map(|r| r.0).collect())
                .collect(),
            frontiers: req.frontier_pools.iter().map(|p| p.kinds.clone()).collect(),
            staging: req
                .host_pools
                .iter()
                .filter(|p| p.handoff_staging_slots > 0)
                .flat_map(|p| {
                    p.domain
                        .kinds_with(Coverage::EveryPage)
                        .chain(p.domain.kinds_with(Coverage::Handoff))
                })
                .collect(),
        }
    }

    pub fn accepts(&self, reply: &RegisterNodeReply) -> bool {
        if self.node.is_some_and(|id| id != reply.node_id)
            || reply.replicas.len() != self.replicas.len()
            || reply.host_pools.len() != self.hosts.len()
            || reply.frontier_pools.len() != self.frontiers.len()
        {
            return false;
        }
        let mut replicas = HashSet::new();
        let mut regions = HashSet::new();
        for (expected, r) in self.replicas.iter().zip(&reply.replicas) {
            if !replicas.insert(r.replica_id) {
                return false;
            }
            match (expected, &r.resources) {
                (Resources::Private, RegisteredResources::Private)
                | (Resources::Leased, RegisteredResources::Leased) => {}
                (Resources::Managed(count), RegisteredResources::Managed(w))
                    if w.workspace_regions.len() == *count
                        && w.workspace_regions.iter().all(|r| regions.insert(*r)) => {}
                _ => return false,
            }
        }
        let mut check = |expected: &[KindId], actual: &[(KindId, RouterRegionId)]| {
            expected.len() == actual.len()
                && expected
                    .iter()
                    .zip(actual)
                    .all(|(k, (got, id))| k == got && regions.insert(*id))
        };
        check(&self.staging, &reply.staging_regions)
            && self
                .hosts
                .iter()
                .zip(&reply.host_pools)
                .all(|(k, (_, r))| check(k, r))
            && self
                .frontiers
                .iter()
                .zip(&reply.frontier_pools)
                .all(|(k, (_, r))| check(k, r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_router::{
        PoolId,
        wire::{RegisteredReplica, RegisteredWorkspace},
    };

    #[test]
    fn validates_complete_non_overlapping_registration_before_rebinding() {
        let shape = RegistrationShape {
            node: Some(NodeId(3)),
            replicas: vec![Resources::Managed(1), Resources::Leased],
            hosts: vec![vec![KindId(0)]],
            frontiers: vec![],
            staging: vec![KindId(0), KindId(2)],
        };
        let mut reply = RegisterNodeReply {
            node_id: NodeId(3),
            host_pools: vec![(PoolId(5), vec![(KindId(0), RouterRegionId(8))])],
            replicas: vec![
                RegisteredReplica {
                    replica_id: ReplicaId(8),
                    resources: RegisteredResources::Managed(RegisteredWorkspace {
                        workspace_pool: PoolId(7),
                        workspace_regions: vec![RouterRegionId(11)],
                    }),
                },
                RegisteredReplica {
                    replica_id: ReplicaId(9),
                    resources: RegisteredResources::Leased,
                },
            ],
            prefill_assembly: None,
            prefill_share_barrier: true,
            staging_regions: vec![
                (KindId(0), RouterRegionId(9)),
                (KindId(2), RouterRegionId(10)),
            ],
            frontier_pools: vec![],
        };
        assert!(shape.accepts(&reply));
        reply.host_pools[0].1[0].1 = RouterRegionId(11);
        assert!(!shape.accepts(&reply));
        reply.host_pools[0].1[0].1 = RouterRegionId(8);
        reply.staging_regions.reverse();
        assert!(!shape.accepts(&reply));
        reply.staging_regions.reverse();
        reply.replicas[1].replica_id = ReplicaId(8);
        assert!(!shape.accepts(&reply));
        reply.replicas[1].replica_id = ReplicaId(9);
        reply.replicas[1].resources = RegisteredResources::Private;
        assert!(!shape.accepts(&reply));
        reply.replicas.clear();
        assert!(!shape.accepts(&reply));
    }
}
