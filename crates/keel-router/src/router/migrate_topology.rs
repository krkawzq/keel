//! Transfer logical membership without carrying Link handles. A shadow must
//! remain inert from import through participant verification and activation.
use super::*;
use crate::cluster::migration::{Membership, at_cut, clock};
use keel_link::{Incarnation, SessionId};
use serde::{Deserialize, Serialize};

pub(super) type Participant = (Addr, String, Incarnation);
type Session = Option<(SessionId, Incarnation)>;

#[derive(Serialize)]
struct Inventory<'a>(#[serde(with = "Membership")] &'a ClusterState);

#[derive(Serialize, Deserialize)]
struct Report(
    #[serde(with = "clock")] Instant,
    crate::wire::NodeHookReport,
);

#[derive(Deserialize)]
struct Topology(
    #[serde(with = "Membership")] ClusterState,
    assignment::ExecutionRegistry,
    session::NodeSessions,
    gateways::Gateways,
    tuning::Fanout,
    Option<PrefillAssemblyConfig>,
    HashMap<NodeId, (IncarnationId, keel_pages::TransferLaneCounters)>,
    keel_pages::TransferLaneCounters,
    Vec<Report>,
    Vec<Participant>,
);

fn verify_participants(
    participants: &[Participant],
    bindings: impl Iterator<Item = (Addr, Session)>,
) -> Result<(), String> {
    let mut expected = HashMap::new();
    let mut peers = HashMap::new();
    for (addr, name, incarnation) in participants {
        if expected.insert(*addr, *incarnation).is_some()
            || peers
                .insert(addr.peer, (name, incarnation))
                .is_some_and(|v| v != (name, incarnation))
        {
            return Err("inconsistent migration participant identities".into());
        }
    }
    let mut seen = HashSet::new();
    for (addr, session) in bindings {
        if !expected.contains_key(&addr)
            || (addr.peer == Peer::LOCAL) != session.is_none()
            || session.is_some_and(|(_, inc)| inc != expected[&addr])
        {
            return Err("unbound migration participant".into());
        }
        seen.insert(addr);
    }
    if seen.len() != expected.len() {
        return Err("unexpected migration participant".into());
    }
    Ok(())
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    fn participant(&self, addr: Addr) -> Result<(Participant, Session), String> {
        let name = self
            .link
            .peer_name(addr.peer)
            .ok_or("unknown participant peer")?;
        let session = self.link.session(addr.peer);
        let incarnation = if addr.peer == Peer::LOCAL {
            self.link.incarnation()
        } else {
            session.ok_or("participant is disconnected")?.1
        };
        Ok(((addr, name, incarnation), session))
    }

    /// Source endpoint addresses with the process identity that must survive
    /// handoff. On a passive shadow these remain in the source namespace.
    pub fn migration_participants(&self) -> Result<Vec<Participant>, String> {
        if let Some(imported) = &self.sessions.imported {
            return Ok(imported.clone());
        }
        self.sessions.validate(&self.router.cluster)?;
        let mut participants = HashMap::new();
        for (addr, session) in self.sessions.bindings().chain(self.gateways.bindings()) {
            let (participant, current) = self.participant(addr)?;
            if session != current {
                return Err("migration participant changed session".into());
            }
            participants.insert(addr, participant);
        }
        let mut participants: Vec<_> = participants.into_values().collect();
        participants.sort_unstable_by_key(|(addr, _, _)| (addr.peer, addr.ep));
        Ok(participants)
    }

    /// All live gateway owners, including a gateway local to the old master.
    pub fn migration_gateways(&self) -> Result<Vec<Participant>, String> {
        let gateways: HashSet<_> = self.gateways.bindings().map(|(addr, _)| addr).collect();
        let mut participants = self.migration_participants()?;
        participants.retain(|(addr, _, _)| gateways.contains(addr));
        Ok(participants)
    }

    pub(super) fn export_topology(&self, now: Instant) -> Result<Vec<u8>, String> {
        self.tuning.check_migration(&self.router.cluster)?;
        let participants = self.migration_participants()?;
        let reports: Vec<_> = self
            .hook_reports
            .values()
            .map(|(at, report)| Report(*at, report.clone()))
            .collect();
        // Named fields preserve nested registration records with optional fields.
        at_cut(now, || {
            rmp_serde::to_vec_named(&(
                Inventory(&self.router.cluster),
                &self.router.executions,
                &self.sessions,
                &self.gateways,
                &self.tuning,
                self.router.initial_assembly,
                &self.router.node_transfer_lanes,
                self.router.retired_transfer_lanes,
                reports,
                participants,
            ))
        })
        .map_err(|e| format!("encode topology: {e}"))
    }

    pub(super) fn import_topology(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
        let mut decoder = rmp_serde::Deserializer::new(std::io::Cursor::new(data));
        let Topology(
            mut cluster,
            mut executions,
            mut sessions,
            gateways,
            tuning,
            assembly,
            lanes,
            retired,
            reports,
            participants,
        ) = at_cut(now, || Topology::deserialize(&mut decoder))
            .map_err(|e| format!("decode topology: {e}"))?;
        if decoder.position() != data.len() as u64 {
            return Err("trailing topology data".into());
        }
        cluster.restore_topology()?;
        executions.rebuild(&cluster)?;
        sessions.validate(&cluster)?;
        gateways.validate()?;
        tuning.check_migration(&cluster)?;
        verify_participants(
            &participants,
            sessions.bindings().chain(gateways.bindings()),
        )?;
        sessions.imported = Some(participants);
        let mut hook_reports = HashMap::new();
        for Report(at, report) in reports {
            if hook_reports.insert(report.node_id, (at, report)).is_some() {
                return Err("duplicate node hook report".into());
            }
        }
        self.router.cluster = cluster;
        self.router.executions = executions;
        self.router.initial_assembly = assembly;
        self.router.node_transfer_lanes = lanes;
        self.router.retired_transfer_lanes = retired;
        self.router.node_known_regions.clear();
        self.sessions = sessions;
        self.gateways = gateways;
        self.tuning = tuning;
        self.hook_reports = hook_reports;
        Ok(())
    }

    /// Install new sessions only after validating the complete source inventory.
    /// The host owns the activation barrier and must keep the shadow unpolled.
    pub fn migration_rebind(&mut self, remap: &HashMap<Addr, Addr>) -> Result<(), String> {
        let participants = self
            .sessions
            .imported
            .as_ref()
            .ok_or("no imported participant set")?;
        self.sessions.validate(&self.router.cluster)?;
        verify_participants(
            participants,
            self.sessions.bindings().chain(self.gateways.bindings()),
        )?;
        let mut routes = HashMap::new();
        let mut destinations = HashSet::new();
        for (old, expected_name, expected_inc) in participants {
            let &new = remap.get(old).ok_or("missing participant route")?;
            let ((_, name, inc), session) = self.participant(new)?;
            if new.ep != old.ep
                || name != *expected_name
                || inc != *expected_inc
                || !destinations.insert(new)
            {
                return Err("participant endpoint or process identity changed".into());
            }
            routes.insert(*old, (new, session));
        }
        if routes
            .values()
            .any(|(addr, session)| self.link.session(addr.peer) != *session)
        {
            return Err("participant session changed during rebind".into());
        }
        self.router.cluster.rebind_topology(remap);
        self.gateways.rebind(&routes);
        self.sessions.rebind(&routes);
        self.router.node_known_regions.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
    use crate::wire::{GatewayClaim, PreprocessWorkerInfo, TuningAck};
    use keel_link::{DialSpec, Link, LinkAddr, LinkConfig, ReplyBody, Retry};

    fn router(link: &Link) -> RouterEndpoint<DefaultRouterPolicy> {
        RouterEndpoint::new(
            Router::new(default_policy(), RouterConfig::default()).with_node_assigner(
                |_: &NodeState, _: &ClusterState| Some(NodeAssignment::default()),
            ),
            link.clone(),
            link.endpoint("router", Default::default()).unwrap(),
        )
    }

    fn reply(
        client: &mut Endpoint,
        source: &Link,
        server: &mut RouterEndpoint<DefaultRouterPolicy>,
    ) -> ReplyBody {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            source.poll();
            server.link.poll();
            server.poll();
            if let Some(Incoming::Reply { result, .. }) = client.poll() {
                return result.unwrap();
            }
            assert!(Instant::now() < until);
        }
    }

    #[test]
    fn local_owners_move_to_tcp_without_reissuing_registration_or_blocks() {
        let a = Link::new(LinkConfig {
            name: "source".into(),
            listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
            ..Default::default()
        })
        .unwrap();
        let b = Link::new(LinkConfig {
            name: "target".into(),
            ..Default::default()
        })
        .unwrap();
        let mut source = router(&a);
        let mut target = router(&b);
        let mut control = a.endpoint("node", Default::default()).unwrap();
        let mut gateway = a.endpoint("gateway", Default::default()).unwrap();
        let addr = source.endpoint.addr();
        let hello = NodeHelloReq {
            node_name: "w".into(),
            proc_name: a.name().into(),
            control_ep: "node".into(),
            link_addr: None,
            transport_peer_addr: "loopback:w".into(),
            incarnation: IncarnationId(42),
            labels: Default::default(),
            role_hint: None,
            inventory: Default::default(),
            await_controller: false,
        };
        control
            .call(addr, &NODE_HELLO, hello.clone(), Default::default())
            .unwrap();
        let id = reply(&mut control, &a, &mut source)
            .take(&NODE_HELLO)
            .unwrap()
            .node_id;
        let registration = RegisterNodeReq {
            node_id: Some(id),
            incarnation: hello.incarnation,
            assignment_generation: 1,
            ..handoff_tests::fixtures::register_req(a.name(), None, vec![], vec![])
        };
        control
            .call(
                addr,
                &REGISTER_NODE,
                registration.clone(),
                Default::default(),
            )
            .unwrap();
        assert_eq!(
            reply(&mut control, &a, &mut source)
                .take(&REGISTER_NODE)
                .unwrap()
                .node_id,
            id
        );
        let claim = GatewayClaim {
            gateway_id: 12,
            instance: 11,
            previous: None,
        };
        gateway
            .call(addr, &CLAIM_GATEWAY, claim, Default::default())
            .unwrap();
        let block = reply(&mut gateway, &a, &mut source)
            .take(&CLAIM_GATEWAY)
            .unwrap()
            .unwrap();
        let now = Instant::now();
        let data = source.export_topology(now).unwrap();
        target.import_topology(&data, now).unwrap();
        assert_eq!(
            source.migration_participants().unwrap(),
            target.migration_participants().unwrap()
        );
        assert_eq!(
            target.migration_gateways().unwrap(),
            vec![(gateway.addr(), a.name().into(), a.incarnation())]
        );

        let peer = b
            .dial(DialSpec {
                name: a.name().into(),
                addr: a.local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while b.session(peer).is_none() || a.session(a.peer(b.name())).is_none() {
            a.poll();
            b.poll();
            assert!(Instant::now() < until);
        }
        let new = |ep: &Endpoint| Addr { peer, ep: ep.id() };
        let mut remap = HashMap::from([(control.addr(), new(&control))]);
        assert!(target.migration_rebind(&remap).is_err());
        remap.insert(gateway.addr(), gateway.addr());
        assert!(target.migration_rebind(&remap).is_err());
        assert_eq!(target.router.cluster.node_by_peer(Peer::LOCAL), Some(id));
        remap.insert(gateway.addr(), new(&gateway));
        target.migration_rebind(&remap).unwrap();
        assert_eq!(target.router.cluster.node_by_peer(peer), Some(id));
        assert_eq!(target.router.cluster.node_by_peer(Peer::LOCAL), None);
        let request = ReqId((block << REQUEST_BLOCK_BITS) | 1);
        assert!(!target.gateways.accepts(gateway.addr(), None, request));
        assert!(
            target
                .gateways
                .accepts(new(&gateway), b.session(peer), request)
        );
        assert!(target.sessions.live_source(
            &target.router.cluster,
            new(&control),
            b.session(peer)
        ));
        let remote = Addr {
            peer: a.peer(b.name()),
            ep: target.endpoint.id(),
        };
        control
            .call(remote, &REGISTER_NODE, registration, Default::default())
            .unwrap();
        assert_eq!(
            reply(&mut control, &a, &mut target)
                .take(&REGISTER_NODE)
                .unwrap()
                .node_id,
            id
        );
        gateway
            .call(remote, &CLAIM_GATEWAY, claim, Default::default())
            .unwrap();
        assert_eq!(
            reply(&mut gateway, &a, &mut target)
                .take(&CLAIM_GATEWAY)
                .unwrap()
                .unwrap(),
            block
        );
        gateway
            .call(
                remote,
                &CLAIM_GATEWAY,
                GatewayClaim {
                    previous: Some(block),
                    ..claim
                },
                Default::default(),
            )
            .unwrap();
        assert_ne!(
            reply(&mut gateway, &a, &mut target)
                .take(&CLAIM_GATEWAY)
                .unwrap()
                .unwrap(),
            block
        );
        assert!(
            target
                .gateways
                .accepts(new(&gateway), b.session(peer), request)
        );
    }

    #[test]
    fn restore_preserves_clocks_allocators_and_rebuilds_workspace_routes() {
        let a = Link::new(LinkConfig::default()).unwrap();
        let b = Link::new(LinkConfig::default()).unwrap();
        let mut source = router(&a);
        let mut target = router(&b);
        let p = handoff_tests::register(&mut source.router, "p", ReplicaRole::Prefill);
        let d = handoff_tests::register(&mut source.router, "d", ReplicaRole::Decode);
        let worker = source.router.cluster.replica(p).unwrap();
        let node = worker.node_id;
        let src = worker.workspace_regions[0];
        let dst = source.router.cluster.replica(d).unwrap().workspace_regions[0];
        source.router.cluster.register_preprocess(
            node,
            "p".into(),
            PreprocessWorkerInfo {
                ep_name: "pp".into(),
                models: vec![],
                cpu_cores: 2,
                stash_capacity_bytes: 64,
            },
        );
        let now = Instant::now();
        source
            .router
            .cluster
            .preprocess_worker_mut(node)
            .unwrap()
            .dispatch
            .charge(now, 23);
        source.router.cluster.node_mut(node).unwrap().last_heartbeat = now;
        source
            .router
            .node_known_regions
            .entry(node)
            .or_default()
            .insert(dst);
        source.router.retired_transfer_lanes.mandatory_completed = 72;
        source.router.cluster.alloc_replica_id();
        source.router.cluster.alloc_node_id();
        let cut = now + Duration::from_millis(100);
        let data = source.export_topology(cut).unwrap();
        let base = cut + Duration::from_secs(31);
        target.import_topology(&data, base).unwrap();
        target.migration_rebind(&HashMap::new()).unwrap();
        assert!(target.router.node_known_regions.is_empty());
        assert_eq!(target.router.retired_transfer_lanes.mandatory_completed, 72);
        let cluster = &mut target.router.cluster;
        assert_eq!(
            cluster.alloc_replica_id(),
            source.router.cluster.alloc_replica_id()
        );
        assert_eq!(
            cluster.alloc_node_id(),
            source.router.cluster.alloc_node_id()
        );
        assert_eq!(
            base - cluster.node(node).unwrap().last_heartbeat,
            Duration::from_millis(100)
        );
        let dispatch = &cluster.preprocess_worker(node).unwrap().dispatch;
        assert_eq!(dispatch.pending(base), 23);
        assert_eq!(dispatch.pending(base + Duration::from_millis(151)), 0);
        assert!(cluster.can_transfer(src, dst));
        cluster.replica_mut(d).unwrap().healthy = false;
        assert!(!cluster.can_transfer(src, dst));
        assert!(
            target
                .import_topology(&data[..data.len() - 1], base)
                .is_err()
        );
        assert!(!target.router.cluster.replica(d).unwrap().healthy);
    }

    #[test]
    fn tuning_must_settle_before_capture() {
        let a = Link::new(LinkConfig::default()).unwrap();
        let b = Link::new(LinkConfig::default()).unwrap();
        let mut source = router(&a);
        let mut target = router(&b);
        let id = handoff_tests::register(&mut source.router, a.name(), ReplicaRole::Prefill);
        let node = source.router.cluster.replica(id).unwrap().node_id;
        let control = a.endpoint("node", Default::default()).unwrap();
        source.router.cluster.node_mut(node).unwrap().control_addr = Some(control.addr());
        source
            .router
            .cluster
            .update_node_links(node, Some(Peer::LOCAL), &a.name().to_owned());
        source.router.cluster.node_mut(node).unwrap().peer = Some(Peer::LOCAL);
        source.sessions = session::NodeSessions::new(&source.router.cluster, &a);
        source.tune_nodes(
            3,
            Default::default(),
            Default::default(),
            Some(Default::default()),
            vec![1],
        );
        let now = Instant::now();
        assert!(source.export_topology(now).is_err());
        let ack = TuningAck {
            stamp: source.tuning_status()[0].0,
            rejection: None,
        };
        source.tuning.ack(&source.router.cluster, ack);
        let data = source.export_topology(now).unwrap();
        target.import_topology(&data, now).unwrap();
        assert_eq!(target.tuning_status()[0].1.unwrap().stamp, ack.stamp);
        assert_eq!(target.tuning.next, source.tuning.next);
        assert!(target.router.initial_assembly.is_some());
    }
}
