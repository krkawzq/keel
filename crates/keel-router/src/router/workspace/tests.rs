use super::*;
use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
use crate::router::handoff_tests::fixtures;
use crate::wire::{CancelJobMsg, ManagedRegistration, PreprocessWorkerInfo, ReplicaRegistration};
use keel_link::{CallOpts, Link};

type TestRouter = Router<DefaultRouterPolicy>;

fn full_decode() -> (TestRouter, ReplicaId, ReplicaId, LeaseId) {
    let mut policy = default_policy();
    policy.prefill.extra_pages = 0;
    policy.prefill.max_dispatch_per_tick = 128;
    policy.decode.offload_wait_threshold = Duration::from_secs(60);
    let mut r = Router::new(policy, RouterConfig::default());
    let caps = fixtures::test_caps("model", 128);
    let replica = |role: ReplicaRole, name: &str, slots| {
        ReplicaRegistration::Managed(ManagedRegistration {
            base_slots_per_kind: vec![],
            active_slots_per_kind: vec![],
            receipt: None,
            role,
            tier: role.can_decode().then(|| TierId::new("fast")),
            ep_name: name.into(),
            capabilities: caps.clone(),
            slots_per_kind: vec![slots],
            exports: vec![],
        })
    };
    let staging = HostPoolRegistration {
        tier: CacheTier::HostLocal,
        domain: CacheDomain::from_capabilities(&caps),
        slots_per_kind: vec![(KindId(0), 32)],
        exports: vec![],
        handoff_staging_slots: 2,
        staging_exports: vec![],
        scope: StorageScope::Local,
    };
    let worker = PreprocessWorkerInfo {
        ep_name: "prep".into(),
        models: vec!["model".into()],
        cpu_cores: 1,
        stash_capacity_bytes: 1 << 20,
    };
    let registration = r
        .register_node(
            fixtures::register_req(
                "producer",
                Some(worker),
                vec![staging],
                vec![
                    replica(ReplicaRole::Prefill, "p", 512),
                    replica(ReplicaRole::Decode, "d", 256),
                ],
            ),
            None,
            None,
        )
        .unwrap();
    let p = registration.replicas[0].replica_id;
    let d = registration.replicas[1].replica_id;
    let rep = r.cluster.replica(d).unwrap();
    let held = r
        .cache
        .admit(
            &r.cluster,
            &AdmitParams {
                domain: &rep.domain,
                workspace: rep.workspace_pool,
                dst_node: rep.node_id,
                keys: &[],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 256,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    assert_eq!(r.cache.pool_available_min(rep.workspace_pool), Some(0));
    assert!(r.can_admit_decode(rep));
    (r, p, d, held.lease)
}

fn prefills(r: &mut TestRouter, n: u64) -> Vec<RunPrefillCmd> {
    for id in 1..=n {
        let job = fixtures::make_job(id, "model", vec![id as u32; 17], vec![id.into()]);
        assert!(r.submit_job(job).accepted);
    }
    r.step();
    let mut commands: Vec<_> = r
        .take_actions()
        .into_iter()
        .filter_map(|action| match action {
            RouterAction::RunPrefill { cmd, .. } => Some(cmd),
            _ => None,
        })
        .collect();
    assert_eq!(commands.len(), n as usize);
    commands.sort_by_key(|cmd| cmd.job.req_id);
    commands
}

fn done(node: NodeId, cmd: &RunPrefillCmd, sealed: bool) -> PrefillDoneMsg {
    PrefillDoneMsg {
        handoff: crate::HandoffDesc {
            req_id: cmd.job.req_id,
            prefill_node: node,
            prefill_replica: cmd.replica_id,
            prefill_lease: cmd.lease,
            first_token: 1,
            first_token_logprob: None,
            sealed_pages: u32::from(sealed),
            tail_pages: vec![(KindId(0), cmd.page_tables[0].1[1])],
            state_slots: vec![],
            prompt_usage: PromptUsage::default(),
        },
        sealed: if sealed {
            vec![(cmd.job.page_keys[0], vec![])]
        } else {
            vec![]
        },
        error: None,
    }
}

#[test]
fn exhausted_decode_does_not_starve_router_rpcs() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    };
    struct Maintenance(Arc<AtomicUsize>);
    impl crate::UsagePolicy for Maintenance {
        fn observe(&mut self, _: &PreprocessedJob) -> crate::UsageObservation {
            Default::default()
        }
        fn cached_tokens(
            &self,
            _: &PreprocessedJob,
            _: crate::DispatchFacts,
            _: crate::UsageObservation,
        ) -> u32 {
            0
        }
        fn maintain(&mut self) {
            self.0.fetch_add(1, Relaxed);
        }
    }
    let (r, p, d, held) = full_decode();
    let calls = Arc::new(AtomicUsize::new(0));
    let mut r = r.with_usage_policy(Maintenance(calls.clone()));
    let cmds = prefills(&mut r, 128);
    let owner = r.cluster.replica(p).unwrap().node_id;
    let pool = r.cluster.replica(d).unwrap().workspace_pool;
    for cmd in &cmds[..64] {
        r.on_prefill_done(done(owner, cmd, false));
    }
    r.workspace.begin(Instant::now());
    for cmd in &cmds[64..] {
        r.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            prefill_lease: cmd.lease,
            req_id: cmd.job.req_id,
            replica_id: p,
            computed_tokens: 0,
            remaining_tokens: 17,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
    }
    assert_eq!((r.decode_queue_len(), r.pending_lead_binds.len()), (64, 64));
    r.config.reclaim_interval = Duration::ZERO;
    let link = Link::new(Default::default()).unwrap();
    let endpoint = link.endpoint("router", Default::default()).unwrap();
    let addr = endpoint.addr();
    let mut gateway = link.endpoint("gateway", Default::default()).unwrap();
    let mut node = link.endpoint("producer", Default::default()).unwrap();
    r.cluster.node_mut(owner).unwrap().control_addr = Some(node.addr());
    let mut service = RouterEndpoint::new(r, link.clone(), endpoint);
    let locate = gateway
        .call(
            addr,
            &LOCATE_PREPROCESS,
            LocatePreprocessReq {
                tier: TierId::new("fast"),
                model_id: Some("model".into()),
                body_bytes: 1,
                has_media_hint: false,
                affinity_key: None,
                gateway_proc: "gateway".into(),
            },
            CallOpts::default(),
        )
        .unwrap();
    let submit = gateway
        .call(
            addr,
            &SUBMIT_JOB,
            fixtures::make_job(129, "model", vec![9], vec![]),
            CallOpts::default(),
        )
        .unwrap();
    let grow = node
        .call(
            addr,
            &GROW_LEASE,
            GrowLeaseReq {
                req_id: ReqId(65),
                lease: cmds[64].lease,
                first_page: 2,
                additional_pages: 1,
            },
            CallOpts::default(),
        )
        .unwrap();
    gateway
        .send(
            addr,
            &CANCEL_JOB,
            CancelJobMsg { req_id: ReqId(1) },
            SendOpts::default(),
        )
        .unwrap();
    node.send(
        addr,
        &PREFILL_DONE,
        done(owner, &cmds[127], false),
        SendOpts::default(),
    )
    .unwrap();

    for i in 0..5 {
        let before = service.router.cache.reclaim_stats(pool).scans;
        let maintenance = calls.load(Relaxed);
        let pass = service.poll_with_yield(RouterBudget::default(), || true);
        assert_eq!(pass.received, 1);
        assert_eq!(calls.load(Relaxed) - maintenance, 1);
        assert!(service.router.cache.reclaim_stats(pool).scans - before <= 1);
        assert_eq!(service.router.lead_cursor.map(|c| c.0), Some(ReqId(65 + i)));
    }
    assert!(service.router.cache.reclaim_stats(pool).scans > 0);
    assert!(!service.router.contains_request(ReqId(1)));
    assert!(service.router.decode_queue.get(ReqId(128)).is_some());
    assert!(service.router.contains_request(ReqId(129)));
    let mut replies = 0;
    while let Some(Incoming::Reply { call, result }) = gateway.poll() {
        if call == locate {
            assert_eq!(
                result
                    .unwrap()
                    .take(&LOCATE_PREPROCESS)
                    .unwrap()
                    .worker_node,
                owner
            );
        } else {
            assert_eq!(call, submit);
            assert!(result.unwrap().take(&SUBMIT_JOB).unwrap().accepted);
        }
        replies += 1;
    }
    assert_eq!(replies, 2);
    let mut granted = false;
    while let Some(event) = node.poll() {
        if let Incoming::Reply { call, result } = event {
            assert_eq!(call, grow);
            let reply = result.unwrap().take(&GROW_LEASE).unwrap();
            assert!(!reply.exhausted);
            assert_eq!(reply.granted[0].1.len(), 1);
            granted = true;
        }
    }
    assert!(granted);

    let r = &mut service.router;
    let before = r.cache.reclaim_stats(pool).scans;
    r.workspace
        .stalled
        .get_mut(&(pool, KindId(0)))
        .unwrap()
        .until = Instant::now() + Duration::from_secs(60);
    r.step();
    assert_eq!(r.cache.reclaim_stats(pool).scans, before);
    assert_eq!(r.lead_cursor.map(|c| c.0), Some(ReqId(77)));
    r.cache.release(held).unwrap();
    assert!(
        !r.workspace
            .pool_paused(&r.cache, r.cluster.replica(d).unwrap())
    );
}

#[test]
fn baseline_uses_open_peers_when_the_first_workspaces_are_leased() {
    use crate::router::handoff_tests::register;
    let (mut r, p, _, _) = full_decode();
    let producer = register(&mut r, "other-p", ReplicaRole::Prefill);
    let decoder = register(&mut r, "other-d", ReplicaRole::Decode);
    let rep = r.cluster.replica(p).unwrap();
    r.cache
        .admit(
            &r.cluster,
            &AdmitParams {
                domain: &rep.domain,
                workspace: rep.workspace_pool,
                dst_node: rep.node_id,
                keys: &[],
                max_use_pages: 0,
                need_boundary: &[],
                total_pages: 512,
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    let cmd = prefills(&mut r, 1).remove(0);
    assert_eq!(cmd.replica_id, producer);
    let node = r.cluster.replica(producer).unwrap().node_id;
    r.on_prefill_done(done(node, &cmd, true));
    r.step();
    assert!(r.take_actions().iter().any(|a| matches!(
        a,
        RouterAction::StartDecode { cmd, .. } if cmd.replica_id == decoder
    )));
}

#[test]
fn offload_threshold_wakes_an_idle_router_without_polling_after_submission() {
    let (mut r, p, d, _) = full_decode();
    r.config.heartbeat_timeout = None;
    r.config.queue_timeout = Duration::ZERO;
    r.config.reclaim_interval = Duration::ZERO;
    let cmd = prefills(&mut r, 1).remove(0);
    let node = r.cluster.replica(p).unwrap().node_id;
    r.cluster.replica_mut(d).unwrap().admin_draining = true;
    r.on_prefill_done(done(node, &cmd, true));
    let id = cmd.job.req_id;
    let start = r.decode_queue.get(id).unwrap().enqueued_at;
    r.step();
    assert!(r.take_actions().is_empty());
    assert_eq!(r.next_deadline(), Some(start + Duration::from_secs(60)));
    r.decode_queue.get_mut(id).unwrap().enqueued_at = start - Duration::from_secs(61);
    r.step();
    assert!(matches!(
        r.take_actions().as_slice(),
        [RouterAction::OffloadHandoff { cmd, .. }] if cmd.req_id == id
    ));
    assert_eq!(r.next_deadline(), None);
}

#[test]
fn decode_workspace_exhaustion_offloads_eligible_prefill() {
    let (mut r, p, d, _) = full_decode();
    let cmds = prefills(&mut r, 2);
    let node = r.cluster.replica(p).unwrap().node_id;
    let pool = r.cluster.replica(p).unwrap().workspace_pool;
    let decoder = r.cluster.replica(d).unwrap();
    assert!(r.can_admit_decode(decoder));
    let decode_pool = decoder.workspace_pool;
    r.on_prefill_done(done(node, &cmds[0], true));
    r.on_prefill_done(done(node, &cmds[1], false));
    r.step();
    assert!(r.take_actions().is_empty());
    assert_eq!(r.cache.reclaim_stats(decode_pool).scans, 1);
    for id in [ReqId(1), ReqId(2)] {
        r.decode_queue.get_mut(id).unwrap().enqueued_at = Instant::now() - Duration::from_secs(61);
    }
    let free = r.cache.pool_available_min(pool).unwrap();
    r.step();
    let actions = r.take_actions();
    let [RouterAction::OffloadHandoff { cmd, .. }] = actions.as_slice() else {
        panic!("{actions:?}")
    };
    assert_eq!(cmd.req_id, ReqId(1));
    assert_eq!(cmd.copies.len(), 1);
    assert_eq!(r.cluster.staging_free_slots(node), 1);
    assert_eq!(r.cache.pool_available_min(pool), Some(free));
    r.step();
    assert!(r.take_actions().is_empty());
    assert_eq!(r.cluster.staging_free_slots(node), 1);
    r.on_handoff_offloaded(HandoffOffloadedMsg {
        req_id: cmd.req_id,
        ticket: keel_engine_protocol::TransferId(cmd.ticket.0 + 1),
        ok: true,
    });
    assert_eq!(r.cache.lease_capacity(cmds[0].lease), Some(2));
    r.on_handoff_offloaded(HandoffOffloadedMsg {
        req_id: cmd.req_id,
        ticket: cmd.ticket,
        ok: false,
    });
    assert_eq!(r.cluster.staging_free_slots(node), 2);
    assert_eq!(r.cache.pool_available_min(pool), Some(free));
    r.step();
    let retry = r.take_actions();
    let [RouterAction::OffloadHandoff { cmd: next, .. }] = retry.as_slice() else {
        panic!("{retry:?}")
    };
    assert_ne!(next.ticket, cmd.ticket);
    r.on_handoff_offloaded(HandoffOffloadedMsg {
        req_id: next.req_id,
        ticket: next.ticket,
        ok: true,
    });
    assert_eq!(r.cache.lease_capacity(cmds[0].lease), None);
    assert!(r.cache.pool_available_min(pool).unwrap() > free);
    let staged = r.decode_queue.get(ReqId(1)).unwrap();
    assert_eq!(staged.location, HandoffLocation::OffloadedToHost);
    assert!(staged.pin.is_some());
    let private = r.decode_queue.get(ReqId(2)).unwrap();
    assert_eq!(private.location, HandoffLocation::OnPrefillGpu);
    assert!(private.staging_grant.is_none());
    assert_eq!(r.cache.lease_capacity(cmds[1].lease), Some(2));
}

#[test]
fn workspace_pressure_reports_physical_shortage() {
    let (mut r, p, d, _) = full_decode();
    let cmds = prefills(&mut r, 2);
    let owner = r.cluster.replica(p).unwrap().node_id;
    let producer = r.cluster.replica(p).unwrap().workspace_pool;
    let pool = r.cluster.replica(d).unwrap().workspace_pool;
    r.on_prefill_done(done(owner, &cmds[0], false));
    r.cluster
        .replica_mut(p)
        .unwrap()
        .prefill_work
        .insert(cmds[1].lease, crate::cluster::PrefillWork::new(64, 32));
    let guard = obs::start(
        obs::Config {
            stderr: false,
            sample_ratio: 1.,
            ..Default::default()
        },
        "router-pressure",
        None,
    )
    .unwrap();
    let trace = obs::new_id();
    let req = ReqId(47110001);
    obs::bind(req.0, trace);
    let kind = KindId(0);
    let plan = ReclaimPlan {
        pool,
        kind,
        target_free: 4,
        max_nodes: 64,
    };
    let now = Instant::now();
    let key = ("decode", d, pool, kind);
    assert!(r.workspace.allow_log(key, now));
    for _ in 0..128 {
        assert!(!r.workspace.allow_log(key, now));
    }
    assert!(r.workspace.allow_log(key, now + LOG_INTERVAL));
    r.prefill_shortage(Some(req), p, 3, Some(1));
    let available = r.cache.pool_available_min(producer).unwrap();
    let projection = ReclaimPlan {
        pool: producer,
        target_free: available + 1,
        ..plan
    };
    r.workspace.logs.remove(&("prefill", p, producer, kind));
    r.note_shortage("prefill", req, p, projection, available, true);
    r.report_pressure(projection, &ReclaimOutcome::default());

    for (stage, progress) in [
        ("grow", ReclaimProgress::NoCandidate),
        ("lead_bind", ReclaimProgress::Pending),
        ("decode", ReclaimProgress::Blocked),
    ] {
        r.workspace.logs.remove(&(stage, d, pool, kind));
        r.note_shortage(stage, req, d, plan, 0, false);
        r.note_shortage(stage, req, d, plan, 0, false);
        if progress == ReclaimProgress::NoCandidate {
            let out = r.drive_reclaim_chain(plan, 0);
            assert_eq!(out.progress, progress);
            continue;
        }
        let blocked = progress == ReclaimProgress::Blocked;
        let result = ReclaimOutcome {
            progress,
            blocked: blocked.then_some(producer),
            blocked_kind: blocked.then_some(kind),
            nodes_scanned: 7,
            downstream_nodes: 2,
            pages_removed: 1,
            ..Default::default()
        };
        r.report_pressure(plan, &result);
    }
    guard.flush();
    let records = obs::query(obs::Query {
        view: obs::View::Detail,
        event: "router.workspace_pressure".into(),
        request_id: format!("{trace:032x}"),
        ..Default::default()
    })
    .unwrap()
    .records;
    assert_eq!(records.len(), 5);
    let fields = |cause: &str| {
        &records
            .iter()
            .find(|r| r.fields["cause"] == cause)
            .unwrap()
            .fields
    };
    for record in &records {
        assert_eq!(record.req_id, req.0.to_string());
        assert_eq!(record.fields["node"], owner.0);
        assert_eq!(record.fields["kind"], 0);
        assert_eq!(record.fields["handoff_pinned_pages"], 2);
        for field in [
            "queue_pinned_pages",
            "active_prefill_pages",
            "moves_in_flight",
            "tickets_outstanding",
            "freed",
            "pages_removed",
        ] {
            assert!(record.fields[field].is_u64());
        }
    }
    assert_eq!(fields("quota")["available"], 1);
    assert_eq!(fields("growth_debt")["growth_debt"], 2);
    assert_eq!(fields("growth_debt")["requested"], available + 1);
    assert_eq!(fields("allocator_exhausted")["quota"], 256);
    assert_eq!(fields("allocator_exhausted")["replica"], d.0);
    assert_eq!(fields("allocator_exhausted")["pool"], pool.0);
    assert_eq!(fields("reclaim_pending")["reclaim_progress"], "pending");
    assert_eq!(fields("reclaim_blocked")["blocked_pool"], producer.0);
    assert_eq!(fields("reclaim_blocked")["blocked_kind"], 0);
    assert_eq!(fields("reclaim_blocked")["nodes_scanned"], 7);
}

#[test]
fn expired_stall_wakes_waiters_behind_the_lead_cursor() {
    let (mut r, p, d, held) = full_decode();
    let cmds = prefills(&mut r, 2);
    for cmd in &cmds {
        r.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            prefill_lease: cmd.lease,
            req_id: cmd.job.req_id,
            replica_id: p,
            computed_tokens: 0,
            remaining_tokens: 17,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        });
    }
    let pool = r.cluster.replica(d).unwrap().workspace_pool;
    let key = (pool, KindId(0));
    r.config.reclaim_interval = Duration::ZERO;
    let retry = r.workspace.stalled[&key].until;
    assert!(r.next_deadline().is_some_and(|at| at <= retry));
    assert!(r.drive_pending_lead_binds(&mut || true));
    r.cache.release(held).unwrap();
    r.begin_workspace(retry);
    assert!(r.drive_pending_lead_binds(&mut || true));
    assert_eq!(r.pending_lead_binds.len(), 1);
    assert!(!r.drive_pending_lead_binds(&mut || true));
    assert!(r.pending_lead_binds.is_empty());
    r.flush_reclaim();
    assert!(!r.workspace.collecting && !r.workspace.draining);
}

#[test]
fn pressure_log_keys_are_bounded_and_reusable() {
    let mut workspace = Workspace::default();
    let now = Instant::now();
    let key = |i| ("grow", ReplicaId(i), PoolId(1), KindId(0));
    for i in 0..MAX_LOG_KEYS as u32 {
        assert!(workspace.allow_log(key(i), now));
    }
    assert!(!workspace.allow_log(key(u32::MAX), now));
    assert_eq!(workspace.logs.len(), MAX_LOG_KEYS);
    assert!(workspace.allow_log(key(u32::MAX), now + LOG_INTERVAL));
    assert_eq!(workspace.logs.len(), 1);
}

#[test]
fn coalesced_reclaim_preserves_maximum_object_size_in_both_orders() {
    let plan = ReclaimPlan {
        pool: PoolId(1),
        kind: KindId(0),
        target_free: 1,
        max_nodes: 64,
    };
    for (first, second, expected) in [
        (Some(64), Some(128), Some(128)),
        (None, Some(64), None),
        (Some(64), None, None),
    ] {
        let mut workspace = Workspace::default();
        workspace.enqueue(plan, first);
        assert_eq!(workspace.take(plan, second), Some((plan, expected)));
    }
}

#[test]
fn reclaim_coalesces_watermarks_and_only_stalls_without_progress() {
    let (mut r, _, d, held) = full_decode();
    let pool = r.cluster.replica(d).unwrap().workspace_pool;
    let kind = KindId(0);
    let plan = ReclaimPlan {
        pool,
        kind,
        target_free: 1,
        max_nodes: 64,
    };
    r.workspace.begin(Instant::now());
    for target_free in [2, 4, 3, 1] {
        r.request_reclaim(ReclaimPlan {
            target_free,
            ..plan
        });
    }
    assert_eq!(r.workspace.plans[&(pool, kind)].0.target_free, 4);
    assert!(!r.flush_reclaim());
    assert_eq!(r.cache.reclaim_stats(pool).scans, 1);
    for progress in [
        ReclaimProgress::NoCandidate,
        ReclaimProgress::Impossible,
        ReclaimProgress::Yield,
        ReclaimProgress::Blocked,
        ReclaimProgress::Pending,
    ] {
        r.workspace.record(
            &r.cache,
            plan,
            &ReclaimOutcome {
                progress,
                ..Default::default()
            },
        );
        assert!(r.workspace.stalled.contains_key(&(pool, kind)));
        r.workspace.begin(r.workspace.next_retry().unwrap());
        assert!(r.workspace.stalled.is_empty());
    }
    for out in [
        ReclaimOutcome {
            progress: ReclaimProgress::Ready,
            ..Default::default()
        },
        ReclaimOutcome {
            freed: 1,
            ..Default::default()
        },
        ReclaimOutcome {
            moves: 1,
            ..Default::default()
        },
        ReclaimOutcome {
            tickets: 1,
            ..Default::default()
        },
    ] {
        r.workspace.record(&r.cache, plan, &out);
        assert!(r.workspace.stalled.is_empty());
    }
    r.cache.release(held).unwrap();
}

#[test]
fn cancelled_submissions_and_grows_leave_capacity_for_a_live_retry() {
    let (mut r, p, _, _held) = full_decode();
    let cmd = prefills(&mut r, 1).pop().unwrap();
    let owner = r.cluster.replica(p).unwrap().node_id;
    let pool = r.cluster.replica(p).unwrap().workspace_pool;
    let before = r.cache.pool_available_min(pool).unwrap();
    let link = Link::new(Default::default()).unwrap();
    let endpoint = link.endpoint("router", Default::default()).unwrap();
    let addr = endpoint.addr();
    let mut gateway = link.endpoint("gateway", Default::default()).unwrap();
    let mut node = link.endpoint("producer", Default::default()).unwrap();
    r.cluster.node_mut(owner).unwrap().control_addr = Some(node.addr());
    let mut service = RouterEndpoint::new(r, link, endpoint);
    let grow = |additional_pages| GrowLeaseReq {
        req_id: cmd.job.req_id,
        lease: cmd.lease,
        first_page: 2,
        additional_pages,
    };

    // Cross several receive slices before the first live request. A stale
    // speculative grow must not reserve the suffix the caller gave up.
    for id in 2..=129 {
        let submit = gateway
            .call(
                addr,
                &SUBMIT_JOB,
                fixtures::make_job(id, "model", vec![9; 17], vec![id.into()]),
                CallOpts::default(),
            )
            .unwrap();
        let speculative = node
            .call(addr, &GROW_LEASE, grow(16), CallOpts::default())
            .unwrap();
        gateway.cancel(submit);
        node.cancel(speculative);
        for caller in [&mut gateway, &mut node] {
            assert!(matches!(
                caller.poll(),
                Some(Incoming::Reply {
                    result: Err(keel_link::Error::Cancelled),
                    ..
                })
            ));
        }
    }
    let live = node
        .call(addr, &GROW_LEASE, grow(1), CallOpts::default())
        .unwrap();
    let queued = service.endpoint().pending();
    assert!(queued > 256);
    for _ in 0..queued {
        let pass = service.poll_budgeted(RouterBudget::default());
        assert!(pass.received > 0);
        if service.endpoint().pending() == 0 {
            break;
        }
        assert!(pass.more);
    }
    let Some(Incoming::Reply { call, result }) = node.poll() else {
        panic!("missing live grant")
    };
    assert_eq!(call, live);
    let reply = result.unwrap().take(&GROW_LEASE).unwrap();
    assert!(!reply.exhausted);
    assert_eq!(reply.granted[0].1.len(), 1);
    assert!(node.poll().is_none() && gateway.poll().is_none());
    assert_eq!(service.router.active_count(), 1);
    assert_eq!(service.router.prefill_queue_len(), 0);
    assert_eq!(
        service.router.cache.pool_available_min(pool),
        Some(before - 1)
    );
}

#[test]
fn lost_grow_reply_can_be_replayed_at_zero_free_slots() {
    let (mut r, p, _, _held) = full_decode();
    let cmd = prefills(&mut r, 1).pop().unwrap();
    let pool = r.cluster.replica(p).unwrap().workspace_pool;
    let available = r.cache.pool_available_min(pool).unwrap();
    let grow = |first_page, additional_pages| GrowLeaseReq {
        req_id: cmd.job.req_id,
        lease: cmd.lease,
        first_page,
        additional_pages,
    };
    let grant = r.on_grow_lease(grow(2, available));
    assert!(!grant.exhausted);
    assert_eq!(r.cache.pool_available_min(pool), Some(0));
    r.workspace.begin(Instant::now());
    for (first, count) in [
        (2, available + 1),
        (3, u32::MAX),
        (available + 3, 1),
        (2, 0),
    ] {
        let denied = r.on_grow_lease(grow(first, count));
        assert!(denied.exhausted && denied.granted.is_empty());
    }
    for (first, count) in [(2, 1), (available, 2), (2, available)] {
        let replay = r.on_grow_lease(grow(first, count));
        assert!(!replay.exhausted);
        let offset = (first - 2) as usize;
        assert_eq!(
            replay.granted[0].1,
            grant.granted[0].1[offset..offset + count as usize]
        );
    }
    assert_eq!(r.cache.pool_available_min(pool), Some(0));
}

#[test]
fn managed_queue_sheds_oversized_bursts_and_reopens_after_cancel() {
    let (mut r, _, _, _held) = full_decode();
    let job = |id, n| fixtures::make_job(id, "model", vec![1; n], vec![]);
    r.tune_limits(RouterConfig {
        max_prefill_queue_requests: 1,
        max_prefill_queue_bytes: 64 << 10,
        ..Default::default()
    });
    assert!(r.submit_job(job(1, 17)).accepted);
    for id in 2..=33 {
        let reply = r.submit_job(job(id, 65_536));
        assert_eq!(reply.reject_error.unwrap().code, "prefill_queue_full");
        assert_eq!(reply.queue_depth, 1);
    }
    assert_eq!(
        r.submit_job(job(1, 17)).reject_error.unwrap().code,
        "duplicate_request_id"
    );
    r.cancel_job(ReqId(1));
    assert_eq!(
        r.submit_job(job(34, 65_536)).reject_error.unwrap().code,
        "prefill_queue_memory_full"
    );
    assert_eq!(r.prefill_queue.total_bytes(), 0);
    assert!(r.submit_job(job(35, 17)).accepted);
    r.step();
    assert!(r.take_actions().iter().any(|action| matches!(
        action, RouterAction::RunPrefill { cmd, .. } if cmd.job.req_id == ReqId(35)
    )));
}

#[test]
fn expiry_backlog_yields_before_planning_and_reopens_at_the_frozen_cutoff() {
    let (mut r, _, _, _) = full_decode();
    for id in 1..=5 {
        assert!(
            r.submit_job(fixtures::make_job(
                id,
                "model",
                vec![1; 17],
                vec![id.into()]
            ))
            .accepted
        );
    }
    let now = Instant::now();
    for id in 2..=3 {
        r.prefill_queue
            .waits
            .enter(ReqId(id), now, Duration::ZERO, Some(Duration::ZERO));
    }
    assert!(r.step_budgeted(1, 1, &mut || false));
    assert!(
        r.actions
            .iter()
            .all(|a| matches!(a, RouterAction::JobFailed { .. }))
    );
    // Later deadlines cannot extend the sweep in front of live work.
    for id in 4..=5 {
        r.prefill_queue.waits.enter(
            ReqId(id),
            Instant::now(),
            Duration::ZERO,
            Some(Duration::ZERO),
        );
    }
    assert!(r.step_budgeted(1, 1, &mut || false));
    assert!(
        r.take_actions().iter().any(
            |a| matches!(a, RouterAction::RunPrefill { cmd,.. } if cmd.job.req_id == ReqId(1))
        )
    );
}

#[test]
fn expired_unsent_offload_releases_staging_and_lease_without_remote_ack() {
    let (mut r, p, _, _) = full_decode();
    let cmd = prefills(&mut r, 1).pop().unwrap();
    let owner = r.cluster.replica(p).unwrap().node_id;
    r.on_prefill_done(done(owner, &cmd, true));
    let id = cmd.job.req_id;
    r.decode_queue.get_mut(id).unwrap().enqueued_at = Instant::now() - Duration::from_secs(61);
    r.step();
    assert_eq!(r.cluster.staging_free_slots(owner), 1);
    r.decode_queue
        .waits
        .enter(id, Instant::now(), Duration::ZERO, Some(Duration::ZERO));
    let actions = r.take_actions();
    assert!(
        !actions
            .iter()
            .any(|a| matches!(a, RouterAction::OffloadHandoff { .. }))
    );
    assert_eq!(
        actions
            .iter()
            .filter(|a| matches!(a,RouterAction::JobFailed { msg,.. } if msg.req_id == id))
            .count(),
        1
    );
    assert_eq!(r.cluster.staging_free_slots(owner), 2);
    assert_eq!(r.cache.lease_capacity(cmd.lease), None);
    assert!(!r.contains_request(id));
}

#[test]
fn queued_vision_work_cannot_outlive_its_admission_deadline() {
    let (mut r, p, _, _) = full_decode();
    let link = Link::new(Default::default()).unwrap();
    let ep = link.endpoint("router", Default::default()).unwrap();
    let mut node = link.endpoint("producer", Default::default()).unwrap();
    let owner = r.cluster.replica(p).unwrap().node_id;
    r.cluster.node_mut(owner).unwrap().control_addr = Some(node.addr());
    r.cluster
        .replica_mut(p)
        .unwrap()
        .capabilities
        .features
        .push(keel_engine_protocol::VISION_BATCH_V1.into());
    let mut job = fixtures::make_job(1, "model", vec![1; 17], vec![1]);
    job.media_spans.push(crate::MediaSpanInput {
        media_id: [1; 16],
        start_token: 0,
        end_token: 2,
    });
    assert!(r.submit_job(job).accepted);
    r.step();
    assert!(r.vision_pending_for(p));
    let mut svc = RouterEndpoint::new(r, link, ep);
    assert!(svc.flush_actions(0, &mut || false));
    svc.router.prefill_queue.waits.enter(
        ReqId(1),
        Instant::now(),
        Duration::ZERO,
        Some(Duration::ZERO),
    );
    svc.flush_actions(16, &mut || false);
    assert!(!svc.router.vision_pending_for(p));
    assert!(!svc.router.contains_request(ReqId(1)));
    while let Some(event) = node.poll() {
        if let Incoming::Message(msg) = event {
            assert_ne!(msg.method(), crate::wire::PREPARE_VISION.id());
        }
    }
}

#[test]
fn recallable_decoder_waits_for_real_producer_progress_but_can_still_receive_work() {
    for push in [true, false] {
        let (mut r, p, d, held) = full_decode();
        r.cache.release(held).unwrap();
        let resource = r.resources.get_mut(&d).unwrap();
        resource.base_role = ReplicaRole::Prefill;
        resource.base_tier = None;
        let cmd = prefills(&mut r, 1).pop().unwrap();
        let owner = r.cluster.replica(p).unwrap().node_id;
        let trigger = |computed_tokens| PrefillLeadTriggerMsg {
            req_id: cmd.job.req_id,
            replica_id: p,
            prefill_lease: cmd.lease,
            computed_tokens,
            remaining_tokens: 17 - computed_tokens,
            ready_full_pages: computed_tokens / 16,
            remaining_steps_est: 1,
        };
        r.on_prefill_lead_trigger(trigger(0));
        r.step();
        assert!(r.take_actions().is_empty());
        assert_eq!(r.cluster.replica(d).unwrap().reserved_seqs, 0);
        if push {
            r.on_prefill_lead_trigger(trigger(16));
            assert!(r.take_actions().iter().any(|a| matches!(a,
                RouterAction::PrepareDecode {cmd, ..} if cmd.replica_id == d
            )));
        } else {
            r.on_prefill_done(done(owner, &cmd, true));
            r.step();
            assert!(r.take_actions().iter().any(|a| matches!(a,
                RouterAction::StartDecode {cmd, ..} if cmd.replica_id == d
            )));
        }
        let decoder = r.cluster.replica(d).unwrap();
        assert_eq!(decoder.reserved_seqs, u32::from(push));
        assert_eq!(decoder.load.active_seqs, u32::from(!push));
    }
}

#[test]
fn migration_keeps_cancelled_offload_until_the_original_ticket_completes() {
    let (mut r, p, _, _) = full_decode();
    let producer = prefills(&mut r, 1).pop().unwrap();
    let node = r.cluster.replica(p).unwrap().node_id;
    r.on_prefill_done(done(node, &producer, true));
    let id = producer.job.req_id;
    r.decode_queue.get_mut(id).unwrap().enqueued_at = Instant::now() - Duration::from_secs(61);
    r.step();
    let RouterAction::OffloadHandoff { cmd, .. } = r.take_actions().remove(0) else {
        panic!()
    };
    let now = Instant::now();
    let data = r.export_work(now).unwrap();
    let (mut b, _, _, _) = full_decode();
    b.cluster = r.cluster;
    b.cache = r.cache;
    b.movement = r.movement;
    b.import_work(&data, now).unwrap();
    b.validate_work_cut().unwrap();
    b.cancel_job(id);
    let data = b.export_work(now).unwrap();
    b.import_work(&data, now).unwrap();
    let reply = |ticket| HandoffOffloadedMsg {
        req_id: id,
        ticket,
        ok: true,
    };
    b.on_handoff_offloaded(reply(keel_engine_protocol::TransferId(cmd.ticket.0 + 1)));
    assert!(b.contains_request(id));
    assert_eq!(b.cluster.staging_free_slots(node), 1);
    assert!(b.cache.lease_capacity(producer.lease).is_some());
    b.on_handoff_offloaded(reply(cmd.ticket));
    b.on_handoff_offloaded(reply(cmd.ticket));
    assert!(!b.contains_request(id));
    assert_eq!(b.cluster.staging_free_slots(node), 2);
    assert!(b.cache.lease_capacity(producer.lease).is_none());
}

#[test]
fn migration_preserves_vision_generation_and_media_ownership() {
    let (mut r, p, _, _) = full_decode();
    let caps = &mut r.cluster.replica_mut(p).unwrap().capabilities;
    caps.features
        .push(keel_engine_protocol::VISION_BATCH_V1.into());
    caps.extensions["vision_cache_tokens"] = 128u64.into();
    let mut job = fixtures::make_job(8, "model", vec![1; 17], vec![1]);
    let id = job.req_id;
    job.media_spans.push(crate::MediaSpanInput {
        media_id: [1; 16],
        start_token: 0,
        end_token: 2,
    });
    assert!(r.submit_job(job).accepted);
    r.step();
    let RouterAction::PrepareVision { cmd, .. } = r.take_actions().remove(0) else {
        panic!()
    };
    let now = Instant::now();
    let data = r.export_work(now).unwrap();
    let (mut b, _, _, _) = full_decode();
    b.cluster = r.cluster;
    b.cache = r.cache;
    b.import_work(&data, now).unwrap();
    let result = |attempt| crate::wire::VisionResult {
        req_id: id,
        replica_id: p,
        attempt,
        error: None,
    };
    b.on_vision_result(result(cmd.attempt + 1));
    assert!(!b.vision[&id].ready);
    assert!(b.vision_pending_for(p));
    b.on_vision_result(result(cmd.attempt));
    assert!(b.vision[&id].ready);
    b.cancel_job(id);
    assert!(!b.vision_pending_for(p));
}
