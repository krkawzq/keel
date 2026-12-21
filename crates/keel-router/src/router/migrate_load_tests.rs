//! Router owner-thread cost with loopback control sessions and simulated engine reports.
//! Run this test alone so the process high-water mark includes only this fixture.
#![cfg(target_os = "linux")]

use super::*;
use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
use crate::wire::{ManagedRegistration, ReplicaRegistration, handoff::BIND};
use handoff_tests::fixtures;
use keel_engine_protocol::TransferId;
use keel_link::{DialSpec, Link, LinkAddr, LinkConfig, Retry};

type TestRouter = Router<DefaultRouterPolicy>;
type Master = RouterEndpoint<DefaultRouterPolicy>;

const DECODE: usize = 15 * 32;
const PULLING: usize = 15;
const PREFILL: usize = 40;
const WAIT_D: usize = 30;
const WAIT_P: usize = 160;
const PAGE: usize = 64;

fn replica(index: usize) -> ReplicaRegistration {
    let mut caps = fixtures::test_caps("model", 32);
    caps.page_tokens = PAGE as u32;
    caps.kv_kinds[0].ranks[0].gpu_ordinal = Some((index % 2) as u32);
    let tier = match index {
        0..5 => None,
        5..12 => Some(TierId::new("fast")),
        _ => Some(TierId::new("standard")),
    };
    ReplicaRegistration::Managed(ManagedRegistration {
        base_slots_per_kind: vec![],
        active_slots_per_kind: vec![],
        receipt: None,
        role: if tier.is_some() {
            ReplicaRole::Decode
        } else {
            ReplicaRole::Prefill
        },
        tier,
        ep_name: format!("replica-{index}"),
        capabilities: caps,
        slots_per_kind: vec![196_608],
        exports: vec![],
    })
}

fn connect(master: &Link, worker: &Link) -> Peer {
    let peer = master
        .dial(DialSpec {
            name: worker.name().into(),
            addr: worker.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while master.session(peer).is_none() || worker.session(worker.peer(master.name())).is_none() {
        master.poll();
        worker.poll();
        assert!(Instant::now() < deadline);
    }
    peer
}

fn masters() -> (Master, Master, Vec<(Link, Endpoint)>) {
    let config = RouterConfig {
        // The harness submits complete page tables and models no periodic heartbeats.
        incremental_prefill_min_pages: 0,
        heartbeat_timeout: None,
        ..Default::default()
    };
    let link = |name: &str| {
        Link::new(LinkConfig {
            name: name.into(),
            ..Default::default()
        })
        .unwrap()
    };
    let a = link("source");
    let b = link("target");
    // Force different peer numbers on the successor.
    b.peer("reserved");
    let mut router = Router::new(default_policy(), config.clone());
    let mut workers = vec![];
    for i in 0..10 {
        let worker = Link::new(LinkConfig {
            name: format!("worker-{i}"),
            listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
            ..Default::default()
        })
        .unwrap();
        let ep = worker.endpoint("node", Default::default()).unwrap();
        let peer = connect(&a, &worker);
        connect(&b, &worker);
        let mut req = fixtures::register_req(
            worker.name(),
            None,
            vec![],
            vec![replica(i * 2), replica(i * 2 + 1)],
        );
        req.incarnation = IncarnationId(100 + i as u64);
        router
            .register_node(req, Some(peer), Some(Addr { peer, ep: ep.id() }))
            .unwrap();
        workers.push((worker, ep));
    }
    let master = |router, link: Link| {
        let ep = link.endpoint("router", Default::default()).unwrap();
        RouterEndpoint::new(router, link, ep)
    };
    let source = master(router, a);
    let mut target = master(Router::new(default_policy(), config), b);
    let manifest = source
        .migration_workers(WorkerTransfer {
            cluster: 1,
            attempt: 7,
            term: 1,
            source_epoch: source.router.master_epoch(),
            target_epoch: target.router.master_epoch(),
        })
        .unwrap();
    target.migration_accept_workers(manifest.clone()).unwrap();
    for key in manifest.lanes() {
        let name = &source.router.cluster.node(key.node_id).unwrap().proc_name;
        let (worker, ep) = workers
            .iter()
            .find(|(link, _)| link.name() == name)
            .unwrap();
        let addr = Addr {
            peer: worker.peer("target"),
            ep: EpId::of("router"),
        };
        ep.send(addr, &BIND, key, Default::default()).unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(5);
    while !target.migration_poll_passive().unwrap() {
        for (worker, _) in &workers {
            worker.poll();
        }
        assert!(Instant::now() < deadline);
    }
    (source, target, workers)
}

fn fill(r: &mut TestRouter) -> Vec<KvLoadedMsg> {
    let mut pending = Vec::new();
    let mut done = Vec::new();
    let mut tokens = 0;
    for i in 0..DECODE + PREFILL + WAIT_D + WAIT_P {
        let id = i as u64 + 1;
        let len = [32_768, 65_536, 131_072][i % 3] - 1;
        tokens += len;
        let input: Vec<_> = (0..len).map(|n| ((i + n) % 32_000) as u32).collect();
        let mut pages = vec![];
        keel_pages::chain(
            keel_pages::Salt::new(1, b"t1"),
            &input,
            PAGE,
            &|_| None,
            &mut pages,
        );
        let keys = pages.into_iter().map(|k| k.0).collect();
        let mut job = fixtures::make_job(id, "model", input, keys);
        if i % 15 >= 7 {
            job.tier = TierId::new("standard");
        }
        let reply = r.submit_job(job);
        assert!(reply.accepted, "{reply:?}");
        if i >= DECODE + PREFILL + WAIT_D {
            continue;
        }
        r.step();
        let mut actions = r.take_actions();
        assert_eq!(actions.len(), 1, "prefill {i}");
        let RouterAction::RunPrefill { node_id, cmd } = actions.pop().unwrap() else {
            panic!("missing prefill {i}");
        };
        if i >= DECODE + WAIT_D {
            continue;
        }
        let pages = cmd.job.page_keys.len();
        assert_eq!(pages, len / PAGE);
        let report = PrefillDoneMsg {
            handoff: crate::HandoffDesc {
                req_id: cmd.job.req_id,
                prefill_node: node_id,
                prefill_replica: cmd.replica_id,
                prefill_lease: cmd.lease,
                first_token: 42,
                first_token_logprob: None,
                sealed_pages: pages as u32,
                tail_pages: vec![(KindId(0), cmd.page_tables[0].1[pages])],
                state_slots: cmd.private_slots,
                prompt_usage: PromptUsage {
                    prompt_tokens: len as u32,
                    ..Default::default()
                },
            },
            sealed: cmd.job.page_keys.into_iter().map(|k| (k, vec![])).collect(),
            error: None,
        };
        // Commit these reports together just before the cut, ahead of the next D sweep.
        if i >= DECODE {
            done.push(report);
            continue;
        }
        r.on_prefill_done(report);
        r.step();
        let mut actions = r.take_actions();
        assert_eq!(actions.len(), 1, "decode {i}");
        let RouterAction::StartDecode { cmd, .. } = actions.pop().unwrap() else {
            panic!("missing decode {i}");
        };
        assert_eq!(cmd.loads.len(), pages);
        let receipt = KvLoadedMsg {
            req_id: cmd.job.req_id,
            ticket: cmd.load_ticket,
            handoff: Some(TransferId(cmd.lease.0)),
            ok: true,
            error: None,
        };
        if i >= DECODE - PULLING {
            pending.push(receipt);
        } else {
            r.on_kv_loaded(receipt);
        }
    }
    for report in done {
        r.on_prefill_done(report);
    }
    eprintln!(
        "tokens={tokens} active={} prefill_queue={} decode_queue={}",
        r.active_count(),
        r.prefill_queue_len(),
        r.decode_queue_len()
    );
    assert_eq!(r.active_count(), DECODE + PREFILL);
    assert_eq!(pending.len(), PULLING);
    assert_eq!(r.prefill_queue_len(), WAIT_P);
    assert_eq!(r.decode_queue_len(), WAIT_D);
    pending
}

fn peak_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap()
}

#[test]
#[ignore = "Linux release load test, run alone with 12 GiB available"]
fn owner_thread_inflight_handoff() {
    let (mut source, mut target, _workers) = masters();
    let pending = fill(&mut source.router);
    source.migration_hold().unwrap();
    let initial = peak_kib();
    let cut = Instant::now();
    let mut base = source.migration_capture(cut, false).unwrap();
    let capture = cut.elapsed();
    let usage = base.remove("usage_base").unwrap();
    let cache = base.remove("cache_base").unwrap();
    let begin = Instant::now();
    target.migration_stage_base(&usage, &cache, cut).unwrap();
    eprintln!(
        "base_capture={capture:?} base_import={:?} usage_bytes={} cache_bytes={}",
        begin.elapsed(),
        usage.len(),
        cache.len()
    );
    drop((base, cache, usage));
    // Settle one pull while the base travels. The remaining tickets cross F.
    let mut pending = pending;
    let ack = pending.pop().unwrap();
    source.router.on_kv_loaded(ack.clone());
    source.router.on_kv_loaded(ack);
    let final_start = Instant::now();
    let image = source.migration_capture(cut, true).unwrap();
    let export = final_start.elapsed();
    let bytes = image.values().map(Vec::len).sum::<usize>();
    let sizes: BTreeMap<_, _> = image.iter().map(|(k, v)| (k.clone(), v.len())).collect();
    eprintln!(
        "export={export:?} bytes={bytes} sizes={sizes:?} initial_peak_kib={initial} export_peak_kib={}",
        peak_kib()
    );
    let start = Instant::now();
    target.migration_restore(image, cut).unwrap();
    let import = start.elapsed();
    let peak = peak_kib();
    eprintln!("import={import:?} restore_peak_kib={peak}");
    assert!(peak < 12 * 1024 * 1024);
    target.migration_check_rebound_workers().unwrap();
    let r = &mut target.router;
    assert_eq!(r.cluster.all_nodes().count(), 10);
    assert_eq!(r.cluster.all_replicas().count(), 20);
    assert_eq!(r.cluster.prefill_replicas().count(), 5);
    for (tier, n) in [("fast", 7), ("standard", 8)] {
        assert_eq!(
            r.cluster
                .decode_replicas_in_tier(&TierId::new(tier))
                .count(),
            n
        );
    }
    let cursor = r
        .events_since(
            Some(source.router.master_epoch()),
            Some(source.router.event_sequence()),
        )
        .predecessor
        .unwrap();
    assert_eq!(cursor.epoch, source.router.master_epoch().to_string());
    assert_eq!(cursor.sequence, source.router.event_sequence());
    assert!(r.export_work(cut).unwrap() == source.router.export_work(cut).unwrap());
    // Apply late and duplicate reports directly to the restored owner, without
    // enabling endpoint dispatch or granting authority to the passive master.
    for receipt in pending {
        let req_id = receipt.req_id;
        let RequestState::Generation(g) = &r.active[&req_id] else {
            panic!("expected an in-flight decode");
        };
        let Some(PullSource::Workspace(_, _, producer, _)) = g.source else {
            panic!("missing producer lease");
        };
        let decoder = g.d.lease;
        assert!(r.cache.lease_depth(producer).is_some());
        r.on_kv_loaded(receipt.clone());
        r.on_kv_loaded(receipt);
        assert_eq!(r.cache.lease_depth(producer), None);
        assert!(r.cache.lease_depth(decoder).is_some());
        assert!(matches!(&r.active[&req_id], RequestState::Generation(g) if g.source.is_none()));
    }
    r.validate_work_cut().unwrap();
    eprintln!("verification_peak_kib={}", peak_kib());
}
