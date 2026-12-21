//! Exercise the same background controller with real Link sessions, Unix
//! region import and independent worker processes, including unclean exit.
use std::process::{Child, Command};
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_gateway::chunk::ChunkController;
use keel_link::{Addr, DialSpec, Endpoint, EpId, Link, LinkAddr, LinkConfig, Retry};
use keel_router::policy::defaults::{DefaultRouterPolicy, default_policy};
use keel_router::wire::{PreprocessWorkerInfo, RegisterNodeReq};
use keel_router::{KvMigrationSpec, NodeLifecycle, Router, RouterEndpoint};
use keel_tokenize::{ChunkClass, ChunkEntry, ChunkStore, SharedChunkStore};
use keel_transport::{ControlConfig, Fabric, FabricConfig};

type Master = RouterEndpoint<DefaultRouterPolicy>;
const KEY: [u8; 16] = [11; 16];

fn link(name: &str) -> Link {
    Link::new(LinkConfig {
        name: name.into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap()
}

fn master(link: &Link) -> Master {
    RouterEndpoint::new(
        Router::new(default_policy(), Default::default()),
        link.clone(),
        link.endpoint("router", Default::default()).unwrap(),
    )
}

fn entry(n: u32) -> Arc<ChunkEntry> {
    Arc::new(ChunkEntry {
        ids: vec![n; 256].into(),
        media: vec![0, 0, 256].into(),
        class: ChunkClass::Session,
        bytes: 1024,
    })
}

struct Worker {
    controller: ChunkController,
    ep: Endpoint,
    store: Arc<SharedChunkStore>,
    link: Link,
}
impl Worker {
    fn new(name: &str, router: LinkAddr) -> Self {
        Self::with_capacity(name, router, 16 << 20)
    }

    fn with_capacity(name: &str, router: LinkAddr, capacity: u64) -> Self {
        let link = link(name);
        let addr = Addr {
            peer: link
                .dial(DialSpec {
                    name: "master".into(),
                    addr: router,
                    retry: Retry::Backoff {
                        initial: Duration::from_millis(5),
                        max: Duration::from_millis(100),
                        attempts: None,
                    },
                })
                .unwrap(),
            ep: EpId::of("router"),
        };
        let ep = link.endpoint("pp", Default::default()).unwrap();
        let path = std::env::temp_dir().join(format!("keel-{}-{name}.sock", std::process::id()));
        let fabric = Fabric::new(FabricConfig {
            name: name.into(),
            cuda: None,
            rdma: None,
            control: Some(ControlConfig {
                unix: Some(path.clone()),
                ..Default::default()
            }),
            ..Default::default()
        })
        .unwrap();
        let store = Arc::new(
            SharedChunkStore::new(
                fabric,
                name.into(),
                format!("unix:{}", path.display()),
                capacity,
                Duration::from_millis(500),
            )
            .unwrap(),
        );
        let controller = ChunkController::new(
            link.clone(),
            addr,
            &ep,
            link.local_addr().map(|a| a.to_string()),
            store.clone(),
        );
        Self {
            controller,
            ep,
            store,
            link,
        }
    }
    fn step(&mut self) {
        self.link.poll();
        while let Some(ev) = self.ep.poll() {
            if self.controller.consume(&ev) {
                self.controller.receive(&self.ep, ev);
            }
        }
        self.controller.drive(&self.ep, Instant::now());
    }
}

fn wait(mut f: impl FnMut() -> bool) {
    let until = Instant::now() + Duration::from_secs(12);
    while !f() {
        assert!(Instant::now() < until, "cache convergence timed out");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn planned_handoff_keeps_source_when_blocked_and_retries_after_uncordon() {
    let cluster = link("master");
    let mut router = master(&cluster);
    let addr = cluster.local_addr().unwrap();
    let mut a = Worker::new("source", addr.clone());
    a.store.put(&[(KEY, entry(42))]);
    wait(|| {
        cluster.poll();
        router.poll();
        a.step();
        a.controller.is_ready() && router.chunk_directory().location(&KEY).is_some()
    });
    let before = router.chunk_directory().location(&KEY).unwrap();
    let node = router
        .router_mut()
        .register_node(
            RegisterNodeReq {
                proc_name: "source".into(),
                control_ep: "node".into(),
                link_addr: None,
                transport_peer_addr: a.store.peer_info().fabric_addr,
                host_mem_bytes: 1 << 30,
                preprocess: Some(PreprocessWorkerInfo {
                    ep_name: "pp".into(),
                    models: vec!["test".into()],
                    cpu_cores: 1,
                    stash_capacity_bytes: 1024,
                }),
                host_pools: vec![],
                frontier_pools: Vec::new(),
                replicas: vec![],
                node_id: None,
                incarnation: Default::default(),
                assignment_generation: 0,
            },
            Some(cluster.peer("source")),
            None,
        )
        .unwrap()
        .node_id;
    let spec = KvMigrationSpec {
        max_tier: None,
        ..Default::default()
    };
    router
        .router_mut()
        .submit_command(
            node,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(spec.clone()),
                timeout_ms: Some(Duration::from_millis(60)).map(|v| v.as_millis() as u64),
                ..Default::default()
            }),
        )
        .unwrap();
    let until = Instant::now() + Duration::from_millis(200);
    wait(|| {
        cluster.poll();
        router.poll();
        a.step();
        Instant::now() >= until
    });
    assert_eq!(
        router.router().cluster().node(node).unwrap().lifecycle,
        NodeLifecycle::Draining
    );
    let mut replacement = cluster.endpoint("replacement", Default::default()).unwrap();
    replacement
        .call(
            router.endpoint().addr(),
            &keel_router::wire::NODE_HELLO,
            keel_router::wire::NodeHelloReq {
                await_controller: false,
                node_name: "source".into(),
                proc_name: "replacement".into(),
                control_ep: "replacement".into(),
                link_addr: None,
                transport_peer_addr: "loopback:replacement".into(),
                incarnation: keel_router::IncarnationId(17),
                labels: Default::default(),
                role_hint: None,
                inventory: Default::default(),
            },
            Default::default(),
        )
        .unwrap();
    wait(|| {
        cluster.poll();
        router.poll();
        matches!(
            replacement.poll(),
            Some(keel_link::Incoming::Reply {
                result: Err(keel_link::Error::Rejected(keel_link::RejectReason::Busy)),
                ..
            })
        )
    });
    assert_eq!(router.chunk_directory().location(&KEY), Some(before));
    assert!(a.store.read_resident(KEY, before.generation).is_some());
    a.store.put(&[([7; 16], entry(7))]);
    assert!(a.store.arena().locate(&[7; 16]).is_none());
    router
        .router_mut()
        .submit_command(node, keel_router::NodeCommand::Resume)
        .unwrap();
    wait(|| {
        cluster.poll();
        router.poll();
        a.step();
        a.store.capacity().accepting_spill
    });
    let mut b = Worker::new("target", addr.clone());
    wait(|| {
        cluster.poll();
        router.poll();
        a.step();
        b.step();
        b.controller.is_ready() && b.store.holder(&KEY).is_some() && b.store.peer_ready("source")
    });
    let mut output = Vec::new();
    b.store.get(&[KEY], &mut output);
    assert_eq!(output[0].as_ref().unwrap().ids, entry(42).ids);
    assert_eq!(b.store.stats().remote_hits, 1);
    assert!(b.store.arena().locate(&KEY).is_none());
    router
        .router_mut()
        .submit_command(
            node,
            keel_router::NodeCommand::Drain(keel_router::DrainSpec {
                migration: Some(spec),
                timeout_ms: None,
                ..Default::default()
            }),
        )
        .unwrap();
    wait(|| {
        cluster.poll();
        router.poll();
        a.step();
        b.step();
        router.router().cluster().node(node).unwrap().lifecycle == NodeLifecycle::Stopped
    });
    let new = router.chunk_directory().location(&KEY).unwrap();
    assert_eq!(new.worker.arena_epoch, b.store.arena_epoch());
    assert_ne!(before.worker, new.worker);
    drop(a);
    let data = b.store.read_resident(KEY, new.generation).unwrap();
    assert_eq!(data.ids, entry(42).ids);
    assert_eq!(data.media, entry(42).media);
}

struct Process(Child, u8);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        self.0.wait().unwrap();
        let _ = std::fs::remove_file(std::env::temp_dir().join(format!(
            "keel-{}-replica{}.sock",
            self.0.id(),
            self.1
        )));
    }
}

fn start_child(addr: &LinkAddr, index: u8) -> Process {
    Process(
        Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "worker_loss_and_replacement", "--nocapture"])
            .env("KEEL_TEST_CHUNK_ADDR", addr.to_string())
            .env("KEEL_TEST_CHUNK_INDEX", index.to_string())
            .spawn()
            .unwrap(),
        index,
    )
}

#[test]
fn worker_loss_and_replacement() {
    if let Ok(addr) = std::env::var("KEEL_TEST_CHUNK_ADDR") {
        let index: u8 = std::env::var("KEEL_TEST_CHUNK_INDEX")
            .unwrap()
            .parse()
            .unwrap();
        let mut w = Worker::new(&format!("replica{index}"), addr.parse().unwrap());
        w.store.put(&[([index; 16], entry(index as u32))]);
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(45) {
            w.step();
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("parent did not stop fixture");
    }
    let cluster = link("master");
    let addr = cluster.local_addr().unwrap();
    let mut router = master(&cluster);
    let mut reader = Worker::new("reader", addr.clone());
    let _survivors = [start_child(&addr, 12), start_child(&addr, 13)];
    let mut previous = None;
    for _ in 0..2 {
        let mut child = start_child(&addr, 11);
        wait(|| {
            assert!(child.0.try_wait().unwrap().is_none());
            cluster.poll();
            router.poll();
            reader.step();
            reader.controller.is_ready()
                && reader.store.holder(&KEY).is_some()
                && (11..=13).all(|n| {
                    reader.store.holder(&[n; 16]).is_some()
                        && reader.store.peer_ready(&format!("replica{n}"))
                })
        });
        let owner = router.chunk_directory().location(&KEY).unwrap().worker;
        assert_ne!(previous, Some(owner));
        previous = Some(owner);
        let mut out = Vec::new();
        reader.store.get(&[KEY, [12; 16], [13; 16]], &mut out);
        for (i, value) in out.iter().enumerate() {
            assert_eq!(value.as_ref().unwrap().ids, entry(11 + i as u32).ids);
        }
        drop(child);
        wait(|| {
            cluster.poll();
            router.poll();
            reader.step();
            router.chunk_directory().location(&KEY).is_none() && reader.store.holder(&KEY).is_none()
        });
        let mut surviving = Vec::new();
        reader.store.get(&[KEY, [12; 16], [13; 16]], &mut surviving);
        assert!(surviving[0].is_none());
        assert_eq!(surviving[1].as_ref().unwrap().ids, entry(12).ids);
        assert_eq!(surviving[2].as_ref().unwrap().ids, entry(13).ids);
    }
}

#[test]
fn inventory_replays_concurrent_changes_after_router_restart() {
    let cluster = link("master");
    let mut r = master(&cluster);
    let mut a = Worker::new("inventory", cluster.local_addr().unwrap());
    for i in 0..2500u128 {
        a.store.put(&[(i.to_le_bytes(), entry(i as u32))]);
    }
    wait(|| {
        cluster.poll();
        r.poll();
        a.step();
        a.controller.is_ready() && r.chunk_directory().len() == 2500
    });
    let old = r.chunk_directory().location(&[0; 16]).unwrap();
    drop(r);
    let mut r = master(&cluster);
    a.store.put(&[(KEY, entry(99))]);
    wait(|| {
        cluster.poll();
        r.poll();
        a.step();
        !r.chunk_directory().is_empty()
    });
    let first = [0; 16];
    assert!(a.store.evict_if_current(first, old.generation));
    a.store.put(&[(first, entry(77))]);
    wait(|| {
        cluster.poll();
        r.poll();
        a.step();
        a.controller.is_ready()
            && r.chunk_directory().len() == 2501
            && r.chunk_directory()
                .location(&first)
                .is_some_and(|v| v.generation != old.generation)
    });
    assert_ne!(
        old.worker.router_epoch,
        r.chunk_directory()
            .location(&first)
            .unwrap()
            .worker
            .router_epoch
    );
    let mut b = Worker::new("late", cluster.local_addr().unwrap());
    wait(|| {
        cluster.poll();
        r.poll();
        a.step();
        b.step();
        b.controller.is_ready() && b.store.stats().mirror_entries == 2501
    });
    assert_eq!(
        b.store.holder(&first).unwrap().generation,
        a.store.arena().locate(&first).unwrap().generation
    );
}

#[test]
fn retry_after_lost_ack_preserves_the_next_batch() {
    use keel_link::{Error, Incoming};
    use keel_router::wire::CHUNK_SYNC;
    let cluster = link("master");
    let mut router = master(&cluster);
    let mut worker = Worker::new("resend", cluster.local_addr().unwrap());
    wait(|| {
        cluster.poll();
        router.poll();
        worker.step();
        worker.controller.is_ready()
    });
    worker.store.put(&[(KEY, entry(1))]);
    let mut injected = false;
    wait(|| {
        cluster.poll();
        router.poll();
        worker.link.poll();
        while let Some(msg) = worker.ep.poll() {
            if let Incoming::Reply {
                call,
                result: Ok(ref body),
            } = msg
                && body.method() == CHUNK_SYNC.id()
                && router.chunk_directory().location(&KEY).is_some()
                && !injected
            {
                // Model a timeout after the master has committed this batch.
                worker.controller.receive(
                    &worker.ep,
                    Incoming::Reply {
                        call,
                        result: Err(Error::Timeout),
                    },
                );
                worker.store.put(&[([12; 16], entry(2))]);
                injected = true;
            } else if worker.controller.consume(&msg) {
                worker.controller.receive(&worker.ep, msg);
            }
        }
        worker.controller.drive(&worker.ep, Instant::now());
        injected && router.chunk_directory().len() == 2 && worker.store.stats().mirror_entries == 2
    });
    let old = router.chunk_directory().location(&KEY).unwrap().worker;
    let peer = cluster.peer("resend");
    cluster.close_session(peer);
    wait(|| {
        cluster.poll();
        router.poll();
        worker.step();
        worker.controller.is_ready()
            && router.chunk_directory().len() == 2
            && router
                .chunk_directory()
                .location(&KEY)
                .is_some_and(|l| l.worker != old && l.worker.arena_epoch == old.arena_epoch)
    });
}

#[test]
fn first_spill_waits_for_peer_dial_and_releases_capacity() {
    let cluster = link("master");
    let mut router = master(&cluster);
    let addr = cluster.local_addr().unwrap();
    let mut a = Worker::with_capacity("sender", addr.clone(), 4096);
    let mut b = Worker::new("receiver", addr);
    a.store.put(&[(KEY, entry(8))]);
    wait(|| {
        cluster.poll();
        router.poll();
        a.step();
        b.step();
        a.controller.is_ready()
            && b.controller.is_ready()
            && b.store.holder(&KEY).is_some()
            && a.store.stats().mirror_entries == 1
    });
    let mut sent = false;
    wait(|| {
        cluster.poll();
        router.poll();
        a.step();
        b.step();
        if !sent {
            a.store.put(&[([21; 16], entry(9))]);
            sent = a.store.stats().spills_enqueued > 0;
        }
        sent && a.store.stats().spill_pending_bytes == 0
            && router.chunk_directory().location(&[21; 16]).is_some()
    });
    let loc = router.chunk_directory().location(&[21; 16]).unwrap();
    assert_eq!(loc.worker.arena_epoch, b.store.arena_epoch());
    assert_eq!(
        b.store.read_resident([21; 16], loc.generation).unwrap().ids,
        entry(9).ids
    );
}
