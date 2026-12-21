//! Three TCP Links exercise real session identities and both owners of the
//! worker mailbox. No engine or network memory registration is required.
use super::*;
use crate::{BuiltNodeWorkload, NodeAgent, NodeAgentConfig, WorkloadContext, WorkloadFactory};
use keel_link::{Envelope, LinkConfig};
use keel_multithread::{LaneConfig, PoolConfig};
use keel_router::wire::handoff::{
    Action, BIND, BOUND, Command, HANDOFF, Key, Phase, RECEIPT, Receipt,
};
use keel_router::wire::{
    AssignNodeSpecCmd, FenceNodeMsg, NODE_HELLO, NodeHelloReply, ShutdownNodeMsg, WORKLOAD_STOPPED,
};

struct Empty;
impl StreamOutputFactory for Empty {
    fn build_stream(&self, _: &str, _: &[u8], _: Vec<String>) -> Result<StreamInit, String> {
        unreachable!()
    }
}
struct ObserveBuild(std::sync::mpsc::Sender<Addr>);
impl WorkloadFactory for ObserveBuild {
    fn build_workload(
        &self,
        _: &NodeAssignment,
        ctx: &WorkloadContext<'_>,
    ) -> Result<BuiltNodeWorkload, String> {
        self.0.send(ctx.router_addr).unwrap();
        Err("return to standby".into())
    }
}

const A: usize = 0;
const B: usize = 1;

struct Peers {
    routers: [Link; 2],
    endpoints: [Endpoint; 2],
    link: Link,
    pool: Pool,
    key: Key,
    node: Option<NodeMaster>,
}

impl Peers {
    fn new() -> Self {
        let routers = ["source", "target"].map(|name| {
            Link::new(LinkConfig {
                name: name.into(),
                listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
                ..Default::default()
            })
            .unwrap()
        });
        let endpoints = routers
            .each_ref()
            .map(|r| r.endpoint("router", Default::default()).unwrap());
        let link = Link::new(LinkConfig {
            name: "worker".into(),
            ..Default::default()
        })
        .unwrap();
        let source = link
            .dial(DialSpec {
                name: routers[A].name().into(),
                addr: routers[A].local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        let until = Instant::now() + Duration::from_secs(5);
        while link.session(source).is_none() {
            assert!(Instant::now() < until);
            link.poll();
            routers[A].poll();
        }
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("stream")],
            ..Default::default()
        })
        .unwrap();
        let key = Key {
            cluster: 1,
            attempt: 1,
            source_epoch: 2,
            target_epoch: 3,
            term: 7,
            node_id: NodeId(8),
            incarnation: IncarnationId(9),
            generation: 4,
        };
        Self {
            routers,
            endpoints,
            link,
            pool,
            key,
            node: None,
        }
    }
    fn addr(&self, which: usize) -> Addr {
        Addr {
            peer: self.link.peer(self.routers[which].name()),
            ep: self.endpoints[which].id(),
        }
    }
    fn worker(&self, which: usize) -> Addr {
        Addr {
            peer: self.routers[which].peer(self.link.name()),
            ep: EpId::of("node"),
        }
    }
    fn progress(&mut self) {
        for r in &self.routers {
            r.poll();
        }
        if let Some(node) = &mut self.node {
            self.link.poll();
            node.poll();
        }
        std::thread::yield_now();
    }
    fn read(&mut self, which: usize) -> Incoming {
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            self.progress();
            if let Some(ev) = self.endpoints[which].poll() {
                return ev;
            }
            assert!(Instant::now() < until, "no message from router {which}");
        }
    }
    fn message(&mut self, which: usize) -> Envelope {
        match self.read(which) {
            Incoming::Message(env) => env,
            other => panic!("unexpected {other:?}"),
        }
    }
    fn send(&self, which: usize, action: Action) {
        self.endpoints[which]
            .send(
                self.worker(which),
                &HANDOFF,
                Command {
                    key: self.key,
                    action,
                },
                SendOpts::default(),
            )
            .unwrap();
    }
    fn receipt(&mut self, which: usize, phase: Phase) {
        assert_eq!(
            self.message(which).take(&RECEIPT).unwrap(),
            Receipt {
                key: self.key,
                phase
            }
        );
    }
    fn prepare(&mut self) {
        self.send(
            A,
            Action::Prepare {
                target_peer: format!(
                    "{}@{}",
                    self.routers[B].name(),
                    self.routers[B].local_addr().unwrap()
                ),
                target_ep: "router".into(),
            },
        );
        assert_eq!(self.message(B).take(&BIND).unwrap(), self.key);
        self.endpoints[B]
            .send(self.worker(B), &BOUND, self.key, SendOpts::default())
            .unwrap();
        self.receipt(A, Phase::Prepared);
    }
    fn seal(&mut self) {
        self.send(A, Action::Seal);
        self.receipt(A, Phase::Sealed);
    }
    fn check_grow(&mut self, which: usize, id: u64) {
        let Incoming::Request(req) = self.read(which) else {
            panic!("expected lease growth after replay")
        };
        let (request, reply) = req.take(&GROW_LEASE).unwrap();
        assert_eq!(request.req_id, ReqId(id));
        reply
            .reply(keel_router::wire::GrowLeaseReply {
                granted: vec![],
                exhausted: true,
            })
            .unwrap();
    }
    fn report(&mut self, ticket: u64) {
        self.node
            .as_mut()
            .unwrap()
            .send_reclaim_done(RouterTicketId(ticket), true);
    }
    fn check_report(&mut self, which: usize, ticket: u64) {
        assert_eq!(
            self.message(which).take(&RECLAIM_DONE).unwrap().ticket,
            RouterTicketId(ticket)
        );
    }
}

#[test]
fn active_handoff_replays_one_fifo_and_fences_old_authority() {
    let mut p = Peers::new();
    let mut config = NodeMasterConfig::new(p.addr(A), "loopback:worker");
    config.node_id = Some(p.key.node_id);
    config.incarnation = p.key.incarnation;
    config.assignment_generation = p.key.generation;
    config.heartbeat_interval = Duration::ZERO;
    let fabric = Fabric::new(Default::default()).unwrap();
    let mut node = NodeMaster::new(
        config,
        p.link.clone(),
        p.link.endpoint("node", Default::default()).unwrap(),
        fabric.clone(),
        Arc::default(),
        &p.pool,
        p.pool.lane("stream").unwrap(),
        Arc::new(Empty),
        vec![],
        vec![],
    )
    .unwrap();
    node.node_id = Some(p.key.node_id);
    node.published_network_kv = true;
    let chunks = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let seen = chunks.clone();
    node.chunk_migration = Some(Box::new(move |route| {
        seen.lock().push(route);
        Ok(())
    }));
    p.node = Some(node);

    p.prepare();
    p.key.term += 1;
    p.send(A, Action::Seal);
    p.receipt(A, Phase::Rejected);
    p.key.term -= 1;
    p.send(A, Action::Seal);
    let until = Instant::now() + Duration::from_secs(5);
    let node = p.node.as_mut().unwrap();
    let env = loop {
        p.routers[A].poll();
        p.link.poll();
        if let Some(Incoming::Message(env)) = node.endpoint.poll() {
            break env;
        }
        assert!(Instant::now() < until);
    };
    node.handoff.handle(
        env,
        crate::handoff::Lane {
            link: &node.link,
            endpoint: &node.endpoint,
            router: &mut node.config.router_addr,
            session: &mut node.router_session,
            workload: (p.key.node_id, p.key.incarnation, p.key.generation),
            ready: true,
            settled: false,
            chunk_migration: node.chunk_migration.as_deref(),
        },
    );
    assert!(!node.handoff.sealed());
    assert!(node.handoff.sealing());
    let demand = |req_id| Notice::NeedGrow {
        req_id,
        lease: EngineLeaseId(req_id),
        first_page: 3,
        additional_pages: 1,
    };
    for id in 100..116 {
        node.handle_replica_notice(ReplicaId(1), demand(id));
    }
    assert!(node.pending_grow_calls.is_empty());
    assert_eq!(node.deferred_grows.len(), 16);
    p.report(10);
    p.check_report(A, 10);
    p.seal();
    p.report(11);
    for _ in 0..32 {
        p.send(A, Action::Abort);
    }
    let until = Instant::now() + Duration::from_secs(5);
    let node = p.node.as_mut().unwrap();
    let mut processed = 0;
    while processed < 32 {
        p.routers[A].poll();
        p.link.poll();
        if let Some(ev) = node.endpoint.poll() {
            if matches!(&ev, Incoming::Message(m) if m.method()==HANDOFF.id()) {
                processed += 1;
            }
            node.handle_incoming(ev);
        }
        assert!(Instant::now() < until);
    }
    assert_eq!(
        node.outbound_ctrl.len(),
        2,
        "one held report and one resume marker"
    );
    p.check_report(A, 11);
    p.receipt(A, Phase::Resumed);
    for id in 100..116 {
        p.check_grow(A, id);
    }
    p.send(A, Action::Activate);
    p.receipt(A, Phase::Rejected);

    p.key.attempt += 1;
    p.prepare();
    p.seal();
    p.report(12);
    p.report(13);
    p.node
        .as_mut()
        .unwrap()
        .handle_replica_notice(ReplicaId(1), demand(500));
    p.send(A, Action::Seal);
    p.receipt(A, Phase::Sealed);
    p.send(A, Action::Activate);
    // Finish activation without polling the outbound queue. Reports arriving
    // after the marker must not postpone growth to the end of a busy FIFO.
    let until = Instant::now() + Duration::from_secs(5);
    let node = p.node.as_mut().unwrap();
    while node.handoff.sealed() {
        p.routers[A].poll();
        p.link.poll();
        if let Some(ev) = node.endpoint.poll() {
            node.handle_incoming(ev);
        }
        assert!(Instant::now() < until);
    }
    for ticket in 20..84 {
        p.report(ticket);
    }
    p.receipt(B, Phase::Active);
    p.check_report(B, 12);
    p.check_report(B, 13);
    p.receipt(B, Phase::CaughtUp);
    p.check_grow(B, 500);
    for ticket in 20..84 {
        p.check_report(B, ticket);
    }
    p.receipt(A, Phase::Active);
    assert_eq!(
        *chunks.lock(),
        [None, Some(p.addr(A)), None, Some(p.addr(B))]
    );

    p.endpoints[A]
        .send(
            p.worker(A),
            &FENCE_NODE,
            FenceNodeMsg {
                node_id: p.key.node_id,
                incarnation: p.key.incarnation,
                reason: "stale".into(),
            },
            SendOpts::default(),
        )
        .unwrap();
    p.send(A, Action::Activate);
    p.receipt(A, Phase::Active);
    p.receipt(B, Phase::Active);
    p.send(B, Action::Abort);
    p.receipt(B, Phase::Rejected);
    let old = p.addr(A);
    p.link.close_session(old.peer);
    p.progress();
    let node = p.node.as_ref().unwrap();
    assert!(node.is_registered() && !node.kv_access_lost() && node.lifecycle_signal().is_none());
    assert!(Arc::ptr_eq(&node.fabric, &fabric));
    assert_eq!(node.config.router_addr, p.addr(B));
    p.report(14);
    p.check_report(B, 14);
}

#[test]
fn standby_handoff_rebinds_probe_and_accepts_successor_commands() {
    let mut p = Peers::new();
    let (notify, changes) = std::sync::mpsc::channel();
    let (built, builds) = std::sync::mpsc::channel();
    let agent = NodeAgent::new(
        NodeAgentConfig::new("worker", p.addr(A), "loopback:worker"),
        p.link.clone(),
        Fabric::new(Default::default()).unwrap(),
        Arc::default(),
        p.pool.clone(),
        p.pool.lane("stream").unwrap(),
        Arc::new(ObserveBuild(built)),
    )
    .unwrap()
    .with_router_change(move |addr| notify.send(addr).unwrap());
    let registered = agent.registration_probe();
    let join = std::thread::spawn(move || agent.run(Arc::default()));
    let Incoming::Request(hello) = p.read(A) else {
        panic!("expected hello")
    };
    let (hello, reply) = hello.take(&NODE_HELLO).unwrap();
    p.key.incarnation = hello.incarnation;
    p.key.generation = 0;
    reply
        .reply(NodeHelloReply {
            node_id: p.key.node_id,
            incarnation: hello.incarnation,
            lifecycle: keel_router::NodeLifecycle::Paused,
            assignment: None,
        })
        .unwrap();
    let output = p.link.endpoint("output", Default::default()).unwrap();
    let kind = keel_link::StreamKind::<(), u32>::new("tokens", 1);
    let mut tx = output
        .open_stream(p.addr(A), &kind, (), StreamOpts::default())
        .unwrap();
    let Incoming::StreamOpen(mut rx) = p.read(A) else {
        panic!("expected stream on original gateway")
    };
    rx.take_head(&kind).unwrap();
    p.prepare();
    p.seal();
    assert!(changes.try_recv().is_err());
    p.send(A, Action::Activate);
    p.receipt(A, Phase::Active);
    p.receipt(B, Phase::Active);
    p.receipt(B, Phase::CaughtUp);
    assert_eq!(changes.try_recv().unwrap(), p.addr(B));
    tx.send(123).unwrap();
    let Incoming::StreamItem { stream, item } = p.read(A) else {
        panic!("old stream was lost")
    };
    assert_eq!(stream, rx.id());
    assert_eq!(item.take(&kind).unwrap(), 123);

    p.key.generation += 1;
    p.endpoints[B]
        .send(
            p.worker(B),
            &ASSIGN_NODE_SPEC,
            AssignNodeSpecCmd {
                node_id: p.key.node_id,
                incarnation: p.key.incarnation,
                assignment: NodeAssignment {
                    generation: p.key.generation,
                    ..Default::default()
                },
            },
            SendOpts::default(),
        )
        .unwrap();
    p.message(B).take(&WORKLOAD_STOPPED).unwrap();
    assert_eq!(builds.try_recv().unwrap(), p.addr(B));

    // Reverse the transfer over the still-live former gateway connection.
    p.endpoints.swap(A, B);
    p.routers.swap(A, B);
    p.key.attempt += 1;
    p.key.term += 1;
    std::mem::swap(&mut p.key.source_epoch, &mut p.key.target_epoch);
    p.prepare();
    p.seal();
    p.send(A, Action::Activate);
    p.receipt(A, Phase::Active);
    p.receipt(B, Phase::Active);
    p.receipt(B, Phase::CaughtUp);
    assert_eq!(changes.try_recv().unwrap(), p.addr(B));

    // The successor was dialed with a 50 ms backoff. Closing its retired
    // session must leave it disconnected even though it is still listening.
    p.link.close_session(p.addr(A).peer);
    let until = Instant::now() + Duration::from_millis(200);
    while Instant::now() < until {
        p.progress();
        assert!(p.link.session(p.addr(A).peer).is_none());
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(registered());
    p.endpoints[B]
        .send(
            p.worker(B),
            &SHUTDOWN_NODE,
            ShutdownNodeMsg {
                node_id: p.key.node_id,
                incarnation: p.key.incarnation,
                generation: p.key.generation,
                reason: "done".into(),
            },
            SendOpts::default(),
        )
        .unwrap();
    let until = Instant::now() + Duration::from_secs(5);
    while !join.is_finished() {
        p.progress();
        assert!(Instant::now() < until);
    }
    join.join().unwrap().unwrap();
    assert!(!registered());
}
