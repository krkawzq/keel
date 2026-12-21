//! A Link peer can reconnect and can serve several control endpoints.
//! The address and its session jointly identify the owner of each registration.
use super::*;
use keel_link::{Incarnation, Link, SessionId, Target};

type Session = Option<(SessionId, Incarnation)>;

#[derive(serde::Serialize, serde::Deserialize)]
struct Owner {
    node_id: NodeId,
    #[serde(skip)]
    announced: Option<u64>,
    incarnation: IncarnationId,
    session: Session,
    // Once the node has started a workload, an identical registration retry
    // must receive its original allocations instead of creating fresh regions.
    registration: Option<Box<(RegisterNodeReq, RegisterNodeReply)>>,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct NodeSessions {
    owners: HashMap<Addr, Owner>,
    #[serde(skip)]
    pub(super) imported: Option<Vec<super::migrate_topology::Participant>>,
    #[serde(skip)]
    next_gc: Option<Instant>,
}

impl NodeSessions {
    pub(super) fn bindings(&self) -> impl Iterator<Item = (Addr, Session)> + '_ {
        self.owners
            .iter()
            .map(|(&addr, owner)| (addr, owner.session))
    }

    pub(super) fn validate(&self, cluster: &ClusterState) -> Result<(), String> {
        for node in cluster.all_nodes() {
            if let Some(addr) = node.control_addr
                && (addr.ep != EpId::of(&node.control_ep)
                    || self
                        .owners
                        .get(&addr)
                        .is_none_or(|o| o.node_id != node.id || o.incarnation != node.incarnation))
            {
                return Err(format!("node {:?} has no matching session", node.id));
            }
        }
        for owner in self.owners.values() {
            // Retired sessions may still be needed solely for late I/O receipts.
            if let Some((req, reply)) = owner.registration.as_deref()
                && (req.node_id != Some(owner.node_id)
                    || req.incarnation != owner.incarnation
                    || reply.node_id != owner.node_id)
            {
                return Err("registration retry identity mismatch".into());
            }
        }
        Ok(())
    }

    pub(super) fn rebind(&mut self, routes: &HashMap<Addr, (Addr, Session)>) {
        self.owners = self
            .owners
            .drain()
            .map(|(old, mut owner)| {
                let (addr, session) = routes[&old];
                owner.session = session;
                owner.announced = None;
                (addr, owner)
            })
            .collect();
        self.imported = None;
    }

    pub(super) fn new(cluster: &ClusterState, link: &Link) -> Self {
        let mut sessions = Self::default();
        for n in cluster.all_nodes() {
            if let Some(addr) = n.control_addr {
                sessions.bind(addr, link.session(addr.peer), n.id, n.incarnation, None);
            }
        }
        sessions
    }

    fn bind(
        &mut self,
        addr: Addr,
        session: Session,
        node_id: NodeId,
        incarnation: IncarnationId,
        registration: Option<Box<(RegisterNodeReq, RegisterNodeReply)>>,
    ) {
        self.owners.insert(
            addr,
            Owner {
                node_id,
                announced: None,
                incarnation,
                session,
                registration,
            },
        );
    }

    // Delivery has already captured the session for any queued SHUTDOWN_NODE.
    // Keep unresolved transfer ownership even if the summary has expired.
    pub(super) fn collect<P: RouterPolicy>(&mut self, router: &Router<P>, now: Instant) {
        if self.next_gc.is_some_and(|at| now < at) {
            return;
        }
        self.next_gc = Some(now + Duration::from_secs(1));
        self.owners.retain(|_, owner| {
            if let Some(node) = router.cluster.node(owner.node_id) {
                if !node.healthy {
                    owner.registration = None;
                }
                true
            } else {
                router.unfenced_operations(owner.node_id) > 0
            }
        });
    }

    pub(super) fn disconnect(&mut self, peer: Peer, session: SessionId) -> Vec<NodeId> {
        let mut lost = Vec::new();
        self.owners.retain(|addr, owner| {
            if addr.peer == peer && owner.session.is_some_and(|(id, _)| id == session) {
                lost.push(owner.node_id);
                false
            } else {
                true
            }
        });
        lost
    }

    fn owner(&self, addr: Addr, session: Session) -> Option<&Owner> {
        self.owners
            .get(&addr)
            .filter(|owner| owner.session == session)
    }

    pub(super) fn source_node(&self, addr: Addr, session: Session) -> Option<NodeId> {
        self.owner(addr, session).map(|o| o.node_id)
    }

    pub(super) fn target(&self, addr: Addr, id: NodeId) -> Option<Target<'static>> {
        let owner = self.owners.get(&addr).filter(|owner| owner.node_id == id)?;
        match owner.session {
            Some((session, _)) => Some(Target::Session(addr, session)),
            None if addr.peer == Peer::LOCAL => Some(Target::Addr(addr)),
            None => None,
        }
    }

    pub(super) fn live_source(&self, cluster: &ClusterState, addr: Addr, session: Session) -> bool {
        self.owner(addr, session).is_some_and(|owner| {
            cluster.node(owner.node_id).is_some_and(|node| {
                node.control_addr == Some(addr) && node.incarnation == owner.incarnation
            })
        })
    }
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    pub(super) fn preconnect_fabric(
        &mut self,
        id: NodeId,
        incarnation: IncarnationId,
        generation: u64,
    ) {
        let Some(node) = self.router.cluster.node(id) else {
            return;
        };
        if node.incarnation != incarnation
            || node.assignment_generation != generation
            || node.lifecycle != NodeLifecycle::Starting
        {
            return;
        }
        let Ok(addr) = node.transport_peer_addr.parse::<std::net::SocketAddr>() else {
            return;
        };
        let Some(owner) = node
            .control_addr
            .and_then(|a| self.sessions.owners.get_mut(&a))
        else {
            return;
        };
        if addr.port() == 0
            || addr.ip().is_unspecified()
            || addr.ip().is_multicast()
            || owner.node_id != id
            || owner.incarnation != incarnation
            || owner.announced == Some(generation)
        {
            return;
        }
        owner.announced = Some(generation);
        for peer in self.router.cluster.all_nodes() {
            if peer.id != id
                && peer.healthy
                && peer.lifecycle == NodeLifecycle::Active
                && !peer.replica_ids.is_empty()
                && let Some(target) = self.node_target(peer.id)
            {
                let _ = self.endpoint.send(
                    target,
                    &crate::wire::PRECONNECT_FABRIC,
                    (peer.id, peer.incarnation, peer.assignment_generation, addr),
                    SendOpts::default(),
                );
            }
        }
    }

    pub(super) fn node_target(&self, id: NodeId) -> Option<Target<'static>> {
        self.sessions.target(self.node_control_addr(id)?, id)
    }

    pub(super) fn handle_hello(&mut self, req: keel_link::Request) {
        let addr = req.from();
        let session = req.source_session();
        let Ok((body, resp)) = req.take(&NODE_HELLO) else {
            return;
        };
        if EpId::of(&body.control_ep) != addr.ep
            || (addr.peer != Peer::LOCAL
                && self.link.peer_name(addr.peer).as_deref() != Some(body.proc_name.as_str()))
        {
            let _ = resp.reject(RejectReason::Dropped);
            return;
        }
        if let Some(owner) = self.sessions.owner(addr, session)
            && body.incarnation <= owner.incarnation
        {
            let name = if body.node_name.is_empty() {
                &body.proc_name
            } else {
                &body.node_name
            };
            let node = self.router.cluster.node(owner.node_id);
            if body.incarnation == owner.incarnation
                && node.is_none_or(|n| {
                    matches!(
                        n.lifecycle,
                        NodeLifecycle::Failed | NodeLifecycle::Deregistered
                    )
                })
            {
                // A failed group can retire after HELLO commits but before its
                // caller receives the reply. Keep the source for late receipts.
                let _ = resp.reject(crate::wire::OBSOLETE_ASSIGNMENT);
            } else if let Some(node) = node
                && node.control_addr == Some(addr)
                && node.name == *name
                && node.proc_name == body.proc_name
                && node.incarnation == body.incarnation
            {
                let _ = resp.reply(NodeHelloReply {
                    node_id: node.id,
                    incarnation: node.incarnation,
                    lifecycle: node.lifecycle,
                    assignment: if node.lifecycle == NodeLifecycle::Starting {
                        node.assignment.clone()
                    } else {
                        None
                    },
                });
            } else {
                let _ = resp.reject(RejectReason::Dropped);
            }
            return;
        }
        match self.router.on_node_hello(body, Some(addr.peer), Some(addr)) {
            Ok(reply) => {
                self.sessions
                    .bind(addr, session, reply.node_id, reply.incarnation, None);
                let _ = resp.reply(reply);
            }
            Err(reason) => {
                let _ = resp.reject(reason);
            }
        }
    }

    pub(super) fn handle_registration(&mut self, req: keel_link::Request) {
        let from = req.from();
        let session = req.source_session();
        let Ok((body, resp)) = req.take(&REGISTER_NODE) else {
            return;
        };
        let addr = Addr {
            peer: from.peer,
            ep: EpId::of(&body.control_ep),
        };
        let instance = body.node_id;
        let incarnation = body.incarnation;
        if (addr.peer != Peer::LOCAL
            && (addr != from
                || self.link.peer_name(addr.peer).as_deref() != Some(body.proc_name.as_str())))
            || (instance.is_some() && from != addr)
        {
            let _ = resp.reject(RejectReason::Dropped);
            return;
        }
        if let Some(id) = instance {
            let Some(owner) = self
                .sessions
                .owner(addr, session)
                .filter(|o| o.node_id == id && o.incarnation == incarnation)
            else {
                let _ = resp.reject(RejectReason::Dropped);
                return;
            };
            // Reject a late generation without fencing its successor.
            if self.router.obsolete_registration(&body) {
                let _ = resp.reject(crate::wire::OBSOLETE_ASSIGNMENT);
                return;
            }
            let Some(node) = self
                .router
                .cluster
                .node(id)
                .filter(|n| n.control_addr == Some(addr) && n.proc_name == body.proc_name)
            else {
                let _ = resp.reject(RejectReason::Dropped);
                return;
            };
            if let Some(registration) = owner.registration.as_deref()
                && registration.0.assignment_generation == body.assignment_generation
            {
                if node.healthy && registration.0 == body {
                    let _ = resp.reply(registration.1.clone());
                } else {
                    let _ = resp.reject(crate::wire::OBSOLETE_ASSIGNMENT);
                }
                return;
            }
        } else if self.sessions.owner(addr, session).is_some_and(|o| {
            self.router
                .cluster
                .node(o.node_id)
                .is_some_and(|n| n.inventory.is_some())
        }) {
            // A standalone registration cannot take over an agent's endpoint.
            let _ = resp.reject(RejectReason::Busy);
            return;
        }
        let registration = instance.map(|_| body.clone());
        match self.router.register_node(body, Some(from.peer), Some(addr)) {
            Ok(reply) => {
                self.sessions.bind(
                    addr,
                    session,
                    reply.node_id,
                    incarnation,
                    registration.map(|b| Box::new((b, reply.clone()))),
                );
                let _ = resp.reply(reply);
            }
            Err(err) => {
                if let Some(node_id) = instance {
                    self.router.actions.push(RouterAction::FenceNode {
                        target_addr: addr,
                        msg: FenceNodeMsg {
                            node_id,
                            incarnation,
                            reason: err.to_string(),
                        },
                    });
                }
                let _ = resp.reject(RejectReason::App(1));
            }
        }
    }
}

impl<P: RouterPolicy> RouterEndpoint<P> {
    // While the control connection survives a timeout the retired executor
    // can still settle precisely the transfers it accepted. The receipts
    // cannot publish any data under the retired registration.
    pub(super) fn retired_receipt(&mut self, env: keel_link::Envelope) {
        let Some(owner) = self.sessions.owner(env.from(), env.source_session()) else {
            return;
        };
        let id = owner.node_id;
        if env.method() == WORKLOAD_STOPPED.id() {
            if let Ok(ack) = env.take(&WORKLOAD_STOPPED)
                && ack.node_id == id
                && ack.incarnation == owner.incarnation
                && let Some(record) = self.router.io_fences.retired.iter_mut().find(|r| {
                    r.node_id == id
                        && r.incarnation == ack.incarnation
                        && r.generation == ack.generation
                        && r.reason == NodeLossReason::StopTimeout
                })
            {
                record.late_stop_ack = true;
            }
            return;
        }
        if self
            .router
            .fence_target(id)
            .is_none_or(|target| target.incarnation != owner.incarnation)
        {
            return;
        }
        if env.method() == RECLAIM_DONE.id() {
            if let Ok(mut done) = env.take(&RECLAIM_DONE)
                && self.router.io_fences.owns_move(id, done.ticket)
            {
                done.ok = false;
                self.router.on_reclaim_done(done);
            }
        } else if env.method() == KV_LOADED.id() {
            if let Ok(mut loaded) = env.take(&KV_LOADED) {
                if let Some(transfer) = loaded.handoff.take() {
                    self.router
                        .retire_pull(id, loaded.req_id, LeaseId(transfer.0));
                }
                if loaded.ticket.is_some_and(|ticket| {
                    self.router.io_fences.owns_load(id, loaded.req_id, ticket)
                }) {
                    loaded.ok = false;
                    self.router.on_kv_loaded(loaded);
                }
            }
        } else if env.method() == FRONTIER_WRITTEN.id() {
            if let Ok(msg) = env.take(&FRONTIER_WRITTEN)
                && msg.writer_fenced
                && self
                    .router
                    .owns_retired_checkpoint(id, msg.req_id, msg.lease)
                && self
                    .router
                    .cache
                    .receive_capture(msg.lease, &msg.domain, msg.reservation)
                && self.router.cache.retire_fenced_captures(msg.lease, false)
            {
                self.router.retire_checkpoint(id, msg.req_id, msg.lease);
            }
        } else if env.method() == FRONTIER_READ_DONE.id() {
            if let Ok(msg) = env.take(&FRONTIER_READ_DONE)
                && self
                    .router
                    .owns_retired_checkpoint(id, msg.req_id, msg.lease)
                && self
                    .router
                    .cache
                    .complete_frontier_read(msg.lease, false, 0)
                && self.router.cache.retire_fenced_captures(msg.lease, true)
            {
                self.router.retire_checkpoint(id, msg.req_id, msg.lease);
            }
        } else if env.method() == crate::wire::PREPARATION_CANCELLED.id() {
            if let Ok((req, lease)) = env.take(&crate::wire::PREPARATION_CANCELLED) {
                self.router.retire_terminal_load(id, req, lease);
            }
        } else if env.method() == PREFILL_HANDOFF_SENT.id() {
            if let Ok(sent) = env.take(&PREFILL_HANDOFF_SENT) {
                self.router.retire_push(id, &sent);
                self.router
                    .retire_terminal_load(id, sent.req_id, sent.prefill_lease);
                self.router
                    .retire_checkpoint(id, sent.req_id, sent.prefill_lease);
            }
        } else if env.method() == PREFILL_DONE.id() {
            if let Ok(done) = env.take(&PREFILL_DONE)
                && done.handoff.prefill_node == id
            {
                self.router.retire_unbound_push(id, &done);
                self.router.retire_terminal_load(
                    id,
                    done.handoff.req_id,
                    done.handoff.prefill_lease,
                );
                self.router
                    .retire_checkpoint(id, done.handoff.req_id, done.handoff.prefill_lease);
            }
        } else if env.method() == FINISH_LEASE.id() {
            if let Ok(done) = env.take(&FINISH_LEASE) {
                self.router
                    .retire_terminal_load(id, done.req_id, done.lease);
                self.router.retire_pull(id, done.req_id, done.lease);
                self.router.retire_checkpoint(id, done.req_id, done.lease);
            }
        } else if env.method() == crate::wire::FRONTIER_PRODUCER.id() {
            use crate::wire::FrontierProducer;
            match env.take(&crate::wire::FRONTIER_PRODUCER) {
                Ok(FrontierProducer::Done(done)) => {
                    self.router.retire_terminal_load(
                        id,
                        done.handoff.req_id,
                        done.handoff.prefill_lease,
                    );
                    self.router.retire_unbound_push(id, &done);
                }
                Ok(FrontierProducer::Sent(sent)) => {
                    self.router
                        .retire_terminal_load(id, sent.req_id, sent.prefill_lease);
                    self.router.retire_push(id, &sent);
                }
                Ok(drained @ FrontierProducer::Drained { req_id, lease }) => {
                    self.router.on_frontier_producer(id, drained);
                    self.router.retire_checkpoint(id, req_id, lease);
                }
                _ => return,
            }
        } else {
            return;
        }
        self.router.prune_retirements();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::{CallOpts, EndpointOpts, LinkConfig};

    #[test]
    fn delayed_down_only_retires_the_matching_control_session() {
        let mut sessions = NodeSessions::default();
        let addr = Addr {
            peer: Peer(8),
            ep: EpId(1),
        };
        let first = Some((SessionId(10), Incarnation(10)));
        let second = Some((SessionId(11), Incarnation(10)));
        sessions.bind(addr, first, NodeId(1), IncarnationId(1), None);
        sessions.bind(
            Addr {
                ep: EpId(2),
                ..addr
            },
            first,
            NodeId(2),
            IncarnationId(2),
            None,
        );
        sessions.bind(addr, second, NodeId(3), IncarnationId(3), None);
        assert_eq!(sessions.disconnect(addr.peer, SessionId(10)), [NodeId(2)]);
        assert_eq!(sessions.source_node(addr, second), Some(NodeId(3)));
        assert!(sessions.source_node(addr, first).is_none());
        assert!(sessions.target(addr, NodeId(1)).is_none());
        assert!(sessions.disconnect(addr.peer, SessionId(10)).is_empty());
        assert!(matches!(
            sessions.target(addr, NodeId(3)),
            Some(Target::Session(_, SessionId(11)))
        ));
    }

    #[test]
    fn managed_retries_reuse_identity_and_reject_a_different_owner() {
        let link = Link::new(LinkConfig {
            name: "router-session".into(),
            ..Default::default()
        })
        .unwrap();
        let router_ep = link.endpoint("router", EndpointOpts::default()).unwrap();
        let addr = router_ep.addr();
        let mut control = link.endpoint("control", EndpointOpts::default()).unwrap();
        let mut other = link.endpoint("other", EndpointOpts::default()).unwrap();
        let mut service = RouterEndpoint::new(
            Router::new(crate::defaults::default_policy(), RouterConfig::default())
                .with_node_assigner(|_: &NodeState, _: &ClusterState| {
                    Some(NodeAssignment::default())
                }),
            link.clone(),
            router_ep,
        );
        let hello = NodeHelloReq {
            node_name: "node".into(),
            proc_name: link.name().into(),
            control_ep: "control".into(),
            link_addr: None,
            transport_peer_addr: "loopback:node".into(),
            incarnation: IncarnationId(44),
            labels: Default::default(),
            role_hint: None,
            inventory: Default::default(),
            await_controller: false,
        };
        let mut join = || {
            control
                .call(addr, &NODE_HELLO, hello.clone(), CallOpts::default())
                .unwrap();
            service.poll();
            let Some(Incoming::Reply {
                result: Ok(reply), ..
            }) = control.poll()
            else {
                panic!("HELLO failed")
            };
            reply.take(&NODE_HELLO).unwrap().node_id
        };
        let id = join();
        assert_eq!(join(), id);
        let register = RegisterNodeReq {
            proc_name: link.name().into(),
            control_ep: hello.control_ep.clone(),
            link_addr: None,
            transport_peer_addr: hello.transport_peer_addr.clone(),
            host_mem_bytes: 4096,
            preprocess: None,
            host_pools: vec![],
            frontier_pools: vec![],
            replicas: vec![],
            node_id: Some(id),
            incarnation: hello.incarnation,
            assignment_generation: 1,
        };
        let mut submit = |ep: &mut Endpoint, reg: RegisterNodeReq| {
            ep.call(addr, &REGISTER_NODE, reg, CallOpts::default())
                .unwrap();
            service.poll();
            let Some(Incoming::Reply { result, .. }) = ep.poll() else {
                panic!("no registration result")
            };
            result.map(|reply| reply.take(&REGISTER_NODE).unwrap().node_id)
        };
        assert!(submit(&mut other, register.clone()).is_err());
        assert_eq!(submit(&mut control, register.clone()).unwrap(), id);
        assert_eq!(submit(&mut control, register.clone()).unwrap(), id);
        assert!(
            submit(
                &mut control,
                RegisterNodeReq {
                    host_mem_bytes: 1024,
                    ..register
                }
            )
            .is_err()
        );
        assert_eq!(
            service.router.cluster.node(id).unwrap().host_mem_bytes,
            4096
        );
        assert_eq!(service.router.cluster.all_nodes().count(), 1);

        let stale = RouterAction::StopWorkload {
            node_id: id,
            msg: StopWorkloadMsg {
                node_id: id,
                generation: 1,
                incarnation: hello.incarnation,
                reason: "maintenance".into(),
            },
        };
        // An unsent invalidation retry without its own wire generation
        // must also be withheld from a newly registered workload.
        service.router.actions.push(stale);
        service.router.actions.push(RouterAction::RegionFailed {
            node_id: id,
            msg: RegionFailedMsg {
                dead_node: NodeId(52),
                regions: vec![RegionId(32)],
                retired_through: Some((1, 1)),
            },
        });
        service.poll_budgeted(RouterBudget {
            outbound: 1,
            ..Default::default()
        });
        assert!(
            matches!(control.poll(), Some(Incoming::Message(env)) if env.method() == STOP_WORKLOAD.id())
        );
        assert_eq!(service.pending_actions_len(), 1);
        service
            .router
            .cluster
            .node_mut(id)
            .unwrap()
            .assignment_generation = 2;
        service.poll();
        assert!(control.poll().is_none());

        // The reply to HELLO can expire before a sibling fails its bind.
        // The still-live session must learn that its original identity is retired.
        service.router.on_node_down(id);
        control
            .call(addr, &NODE_HELLO, hello.clone(), CallOpts::default())
            .unwrap();
        service.poll();
        assert!(matches!(
            control.poll(),
            Some(Incoming::Reply {
                result: Err(keel_link::Error::Rejected(crate::wire::OBSOLETE_ASSIGNMENT)),
                ..
            })
        ));
        control
            .call(
                addr,
                &NODE_HELLO,
                NodeHelloReq {
                    incarnation: IncarnationId(45),
                    ..hello
                },
                CallOpts::default(),
            )
            .unwrap();
        service.poll();
        let Some(Incoming::Reply {
            result: Ok(body), ..
        }) = control.poll()
        else {
            panic!("new identity must be admitted")
        };
        let next = body.take(&NODE_HELLO).unwrap();
        assert_ne!(next.node_id, id);
        assert!(next.assignment.is_some());
    }
}
